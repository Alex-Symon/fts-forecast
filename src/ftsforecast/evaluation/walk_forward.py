"""Послідовна (walk-forward) валідація без доступу до майбутніх даних."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..models import Forecaster


@dataclass(frozen=True)
class WalkForwardResult:
    """Прогнози та факт для кожного вікна; рядок = вікно, стовпець = крок."""

    last: np.ndarray
    actual: np.ndarray
    predicted: np.ndarray

    @property
    def window_losses(self) -> np.ndarray:
        """Середній квадрат похибки в кожному вікні."""
        return np.mean((self.actual - self.predicted) ** 2, axis=1)

    @property
    def relative_errors(self) -> np.ndarray:
        """Похибки у частках від останньої відомої ціни."""
        return (self.actual - self.predicted) / self.last[:, None]


def walk_forward(
    factory: Callable[[], Forecaster],
    series: np.ndarray,
    horizon: int,
    windows: int,
    refit_every: int = 1,
) -> WalkForwardResult:
    """Перевірити модель на останніх windows неперекривних вікнах ряду."""
    first = len(series) - windows * horizon
    if windows < 1 or first < 2:
        raise ValueError("Замало даних для такої кількості вікон")
    last, actual, predicted = [], [], []
    model = factory()
    for index in range(windows):
        origin = first + index * horizon
        history = series[:origin]
        if index % refit_every == 0:
            model = factory().fit(history)
        last.append(history[-1])
        actual.append(series[origin : origin + horizon])
        predicted.append(model.predict(history, horizon))
    return WalkForwardResult(np.array(last), np.array(actual), np.array(predicted))
