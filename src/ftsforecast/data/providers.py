"""Адаптери конкретних джерел і обгортки над ними."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..domain import DataNotFound, PriceSeries, ProviderError
from .base import PriceProvider, frame_to_series

log = logging.getLogger(__name__)


class CsvProvider(PriceProvider):
    """Котирування з локальних файлів <TICKER>.csv (стовпці Date, Close)."""

    name = "csv"

    def __init__(self, directory: Path) -> None:
        self._directory = Path(directory)

    def load(self, ticker: str) -> PriceSeries:
        path = self._directory / f"{ticker}.csv"
        if path.resolve().parent != self._directory.resolve() or not path.is_file():
            raise DataNotFound(ticker)
        return frame_to_series(pd.read_csv(path, index_col="Date"), ticker, self.name)


class YahooProvider(PriceProvider):
    """Адаптер бібліотеки yfinance."""

    name = "yahoo"

    def __init__(self, fetch: Callable[[str], pd.DataFrame] | None = None) -> None:
        self._fetch = fetch or self._history

    def load(self, ticker: str) -> PriceSeries:
        try:
            frame = self._fetch(ticker)
        except DataNotFound:
            raise
        except Exception as error:  # мережа й бібліотека піднімають різні винятки
            raise ProviderError(f"yahoo: {type(error).__name__}") from error
        if frame is None or frame.empty:
            raise DataNotFound(ticker)
        return frame_to_series(frame, ticker, self.name)

    @staticmethod
    def _history(ticker: str) -> pd.DataFrame:
        """Запитати котирування; відсутній тікер відрізнити від збою сервісу."""
        import yfinance  # pylint: disable=import-outside-toplevel
        from yfinance.exceptions import (  # pylint: disable=import-outside-toplevel
            YFTickerMissingError,
        )

        yfinance.config.debug.hide_exceptions = False
        try:
            return yfinance.Ticker(ticker).history(period="5y", auto_adjust=True)
        except YFTickerMissingError as error:
            raise DataNotFound(ticker) from error


class AlphaVantageProvider(PriceProvider):
    """Адаптер сервісу Alpha Vantage.

    Повну історію сервіс віддає лише за платним ключем (outputsize=full).
    """

    name = "alphavantage"
    _URL = (
        "https://www.alphavantage.co/query?function=TIME_SERIES_DAILY"
        "&outputsize=full&datatype=csv&symbol={ticker}&apikey={key}"
    )

    def __init__(
        self, key: str, read_csv: Callable[..., pd.DataFrame] = pd.read_csv
    ) -> None:
        self._key = key
        self._read_csv = read_csv

    def load(self, ticker: str) -> PriceSeries:
        if not self._key:
            raise ProviderError("alphavantage: не задано FTS_ALPHAVANTAGE_KEY")
        try:
            frame = self._read_csv(self._URL.format(ticker=ticker, key=self._key))
        except Exception as error:
            raise ProviderError("alphavantage: сервіс недоступний") from error
        if "timestamp" not in frame.columns:
            if "Error Message" in frame.to_string():
                raise DataNotFound(ticker)
            raise ProviderError("alphavantage: сервіс відмовив у доступі до даних")
        frame = frame.set_index("timestamp").rename(columns={"close": "Close"})
        return frame_to_series(frame, ticker, self.name)


class FallbackProvider(PriceProvider):
    """Опитує джерела по черзі, доки одне з них не поверне дані."""

    name = "fallback"

    def __init__(self, providers: Sequence[PriceProvider]) -> None:
        if not providers:
            raise ValueError("Потрібне хоча б одне джерело")
        self._providers = tuple(providers)

    def load(self, ticker: str) -> PriceSeries:
        failure: ProviderError | None = None
        for provider in self._providers:
            try:
                return provider.load(ticker)
            except DataNotFound:
                log.info("%s: немає даних для %s", provider.name, ticker)
            except ProviderError as error:
                log.warning("Джерело %s недоступне: %s", provider.name, error)
                failure = error
        if failure is not None:
            raise failure
        raise DataNotFound(ticker)


class CachedProvider(PriceProvider):
    """Декоратор: зберігає відповідь джерела в пам'яті протягом ttl секунд."""

    name = "cached"

    def __init__(
        self,
        inner: PriceProvider,
        ttl: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._ttl = ttl
        self._clock = clock
        self._items: dict[str, tuple[float, PriceSeries]] = {}

    def load(self, ticker: str) -> PriceSeries:
        now = self._clock()
        hit = self._items.get(ticker)
        if hit is not None and now - hit[0] < self._ttl:
            return hit[1]
        series = self._inner.load(ticker)
        self._items[ticker] = (now, series)
        return series


def build_provider(settings: Settings) -> PriceProvider:
    """Зібрати ланцюжок джерел за налаштуваннями."""
    builders: dict[str, Callable[[], PriceProvider]] = {
        "csv": lambda: CsvProvider(settings.data_dir),
        "yahoo": YahooProvider,
        "alphavantage": lambda: AlphaVantageProvider(settings.alphavantage_key),
    }
    unknown = [name for name in settings.providers if name not in builders]
    if unknown:
        raise ValueError(f"Невідомі джерела даних: {', '.join(unknown)}")
    chain = FallbackProvider([builders[name]() for name in settings.providers])
    return CachedProvider(chain, settings.cache_ttl)
