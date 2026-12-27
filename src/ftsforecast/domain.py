"""Сутності предметної області та винятки. Не залежать від інших модулів."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class ForecastError(Exception):
    """Базовий виняток системи."""


class InvalidRequest(ForecastError):
    """Некоректні параметри запиту."""


class DataNotFound(ForecastError):
    """Жодне джерело не має даних для тікера."""


class ProviderError(ForecastError):
    """Джерело даних недоступне або повернуло несподіваний формат."""


@dataclass(frozen=True)
class PriceSeries:
    """Ряд цін закриття одного активу."""

    ticker: str
    dates: pd.DatetimeIndex
    close: np.ndarray
    source: str

    def __post_init__(self) -> None:
        if len(self.dates) != len(self.close):
            raise ValueError("Кількість дат і цін не збігається")
        if len(self.close) == 0:
            raise ValueError("Порожній ряд")
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("Дати мають бути унікальними та впорядкованими")
        if not np.isfinite(self.close).all():
            raise ValueError("Ряд містить пропуски")

    def __len__(self) -> int:
        return len(self.close)

    @property
    def last_close(self) -> float:
        """Остання відома ціна."""
        return float(self.close[-1])

    def tail(self, count: int) -> "PriceSeries":
        """Останні count спостережень."""
        return PriceSeries(
            self.ticker, self.dates[-count:], self.close[-count:], self.source
        )

    def future_dates(self, horizon: int) -> pd.DatetimeIndex:
        """Наступні дати торгів: робочі дні або всі дні, якщо актив торгується у вихідні."""
        trades_weekends = bool((self.dates.day_of_week >= 5).any())
        start = self.dates[-1] + pd.Timedelta(days=1)
        return pd.date_range(
            start, periods=horizon, freq="D" if trades_weekends else "B"
        )


@dataclass(frozen=True)
class ModelScore:
    """Похибки моделі на walk-forward валідації."""

    name: str
    title: str
    rmse: float
    mae: float
    rel_rmse: float | None
    direction: float | None
    p_value: float | None


@dataclass(frozen=True)
class SelectionReport:
    """Результат автоматичного вибору моделі."""

    chosen: str
    best_by_error: str
    fallback: bool
    windows: int
    scores: tuple[ModelScore, ...]


@dataclass(frozen=True)
class ForecastResult:
    """Повна відповідь системи на запит користувача."""

    ticker: str
    source: str
    horizon: int
    last_date: pd.Timestamp
    last_close: float
    report: SelectionReport
    holdout_rmse: float
    holdout_naive_rmse: float
    dates: pd.DatetimeIndex
    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @property
    def outlook(self) -> str:
        """Напрям руху; «невизначено», якщо інтервал містить поточну ціну."""
        if self.lower[-1] > self.last_close:
            return "зростання"
        if self.upper[-1] < self.last_close:
            return "зниження"
        return "невизначено"
