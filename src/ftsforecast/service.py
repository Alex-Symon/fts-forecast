"""Фасад: єдина точка входу для вебінтерфейсу, REST API та командного рядка."""

from __future__ import annotations

import re

import numpy as np

from .config import Settings
from .data import PriceProvider, build_provider
from .domain import ForecastResult, InvalidRequest, PriceSeries
from .evaluation import interval_bounds, rmse
from .models import available_models, model_factory
from .selection import BASELINE, ModelSelector

_TICKER = re.compile(r"^[A-Z0-9^][A-Z0-9.^=\-]{0,14}$")
_CACHE_SIZE = 256


class ForecastService:
    """Координує отримання даних, вибір моделі та побудову прогнозу."""

    def __init__(
        self, provider: PriceProvider, selector: ModelSelector, settings: Settings
    ) -> None:
        self._provider = provider
        self._selector = selector
        self._settings = settings
        self._results: dict[tuple, ForecastResult] = {}

    def series(self, ticker: str) -> PriceSeries:
        """Ряд цін для перевіреного тікера."""
        ticker = ticker.strip().upper()
        if not _TICKER.match(ticker) or ".." in ticker:
            raise InvalidRequest("Некоректний тікер")
        return self._provider.load(ticker).tail(self._settings.history)

    def forecast(self, ticker: str, horizon: int) -> ForecastResult:
        """Обрати модель, оцінити її на відкладених даних і побудувати прогноз."""
        if not 1 <= horizon <= self._settings.max_horizon:
            raise InvalidRequest(
                f"Горизонт має бути від 1 до {self._settings.max_horizon} днів"
            )
        series = self.series(ticker)
        key = (series.ticker, horizon, series.dates[-1], series.last_close)
        if key not in self._results:
            if len(self._results) >= _CACHE_SIZE:
                self._results.pop(next(iter(self._results)))
            self._results[key] = self._compute(series, horizon)
        return self._results[key]

    def models(self) -> dict[str, str]:
        """Моделі, увімкнені в налаштуваннях."""
        titles = available_models()
        return {name: titles[name] for name in self._settings.models}

    def _compute(self, series: PriceSeries, horizon: int) -> ForecastResult:
        close = series.close
        holdout_windows = max(1, int(len(close) * self._settings.holdout) // horizon)
        development = close[: len(close) - holdout_windows * horizon]
        report = self._selector.select(development, horizon)

        # Відкладена вибірка не бере участі у виборі моделі
        holdout = self._selector.validate(
            report.chosen, close, horizon, holdout_windows
        )
        naive = self._selector.validate(BASELINE, close, horizon, holdout_windows)
        validation = self._selector.validate(
            report.chosen, development, horizon, report.windows
        )

        model = self._selector.factory(report.chosen)().fit(close)
        values = model.predict(close, horizon)
        errors = np.vstack([validation.relative_errors, holdout.relative_errors])
        low, high = interval_bounds(errors)
        return ForecastResult(
            ticker=series.ticker,
            source=series.source,
            horizon=horizon,
            last_date=series.dates[-1],
            last_close=series.last_close,
            report=report,
            holdout_rmse=rmse(holdout.actual, holdout.predicted),
            holdout_naive_rmse=rmse(naive.actual, naive.predicted),
            dates=series.future_dates(horizon),
            values=values,
            lower=values + low * series.last_close,
            upper=values + high * series.last_close,
        )


def build_service(settings: Settings | None = None) -> ForecastService:
    """Зібрати сервіс з усіма залежностями (composition root)."""
    settings = settings or Settings.from_env()
    selector = ModelSelector(
        {name: model_factory(name) for name in settings.models},
        windows=settings.windows,
        min_train=settings.min_train,
        alpha=settings.alpha,
        refit_every=settings.refit_every,
    )
    return ForecastService(build_provider(settings), selector, settings)
