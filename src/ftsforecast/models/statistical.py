"""Статистичні моделі: ARIMA, експоненційне згладжування, лінійна регресія."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .base import Forecaster, register


@register
class ArimaForecaster(Forecaster):
    """ARIMA; типовий порядок (6, 1, 0) успадковано від початкової системи."""

    name = "arima"
    title = "ARIMA"

    def __init__(self, order: tuple[int, int, int] = (6, 1, 0)) -> None:
        self._order = order
        self._result = None
        self._fitted_length = -1

    def fit(self, history: np.ndarray) -> "ArimaForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._result = ARIMA(history, order=self._order).fit()
        self._fitted_length = len(history)
        return self

    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        if self._result is None:
            raise RuntimeError("Модель не навчено")
        result = self._result
        if len(history) != self._fitted_length:
            result = result.apply(history)
        return np.asarray(result.forecast(horizon))


@register
class EtsForecaster(Forecaster):
    """Експоненційне згладжування Хольта із загасальним трендом."""

    name = "ets"
    title = "Експоненційне згладжування"

    def __init__(self) -> None:
        self._params: dict[str, float] = {}

    def fit(self, history: np.ndarray) -> "EtsForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = self._model(history).fit()
        self._params = {
            "smoothing_level": fitted.params["smoothing_level"],
            "smoothing_trend": fitted.params["smoothing_trend"],
            "damping_trend": fitted.params["damping_trend"],
        }
        return self

    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = self._model(history).fit(optimized=False, **self._params)
        return np.asarray(fitted.forecast(horizon))

    @staticmethod
    def _model(history: np.ndarray) -> ExponentialSmoothing:
        return ExponentialSmoothing(
            history, trend="add", damped_trend=True, initialization_method="heuristic"
        )


@register
class LinearForecaster(Forecaster):
    """Лінійна регресія ціни на її значення lag днів тому.

    Логіку перенесено з початкової системи, але без множника 1,04.
    """

    name = "linear"
    title = "Лінійна регресія"

    def __init__(self, lag: int = 7) -> None:
        self._lag = lag
        self._regression = LinearRegression()

    def fit(self, history: np.ndarray) -> "LinearForecaster":
        self._regression.fit(history[: -self._lag].reshape(-1, 1), history[self._lag :])
        return self

    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        path = list(history[-self._lag :])
        for step in range(horizon):
            path.append(float(self._regression.predict([[path[step]]])[0]))
        return np.array(path[self._lag :])
