"""Базові моделі, з якими порівнюють усі інші."""

from __future__ import annotations

import numpy as np

from .base import Forecaster, register


@register
class NaiveForecaster(Forecaster):
    """Наївний прогноз: ціна не зміниться."""

    name = "naive"
    title = "Наївний прогноз"

    def fit(self, history: np.ndarray) -> "NaiveForecaster":
        return self

    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        return np.full(horizon, history[-1])


@register
class DriftForecaster(Forecaster):
    """Випадкове блукання з дрейфом: середня зміна зберігається."""

    name = "drift"
    title = "Випадкове блукання з дрейфом"

    def __init__(self) -> None:
        self._drift = 0.0

    def fit(self, history: np.ndarray) -> "DriftForecaster":
        self._drift = float((history[-1] - history[0]) / (len(history) - 1))
        return self

    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        return history[-1] + self._drift * np.arange(1, horizon + 1)
