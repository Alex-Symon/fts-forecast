"""Регресійні тести: перенесені алгоритми відтворюють результати початкової системи.

Еталон знято з незміненого коду на 502 цінах закриття S&P 500 (2017–2018).
"""

import numpy as np
import pytest

from ftsforecast.evaluation import rmse, walk_forward
from ftsforecast.models import model_factory

HORIZON = 7


def test_arima_reproduces_every_legacy_prediction(close, golden):
    result = walk_forward(
        model_factory("arima"), close, horizon=1, windows=101, refit_every=1
    )
    np.testing.assert_allclose(
        result.predicted.ravel(), golden["arima_predictions"], rtol=1e-6
    )
    assert rmse(result.actual, result.predicted) == pytest.approx(
        golden["arima_rmse"], abs=0.01
    )


def test_linear_regression_matches_after_removing_multiplier(close, golden):
    train = int(0.8 * len(close))
    model = model_factory("linear")().fit(close[: train + HORIZON])
    forecast = model.predict(close, HORIZON)
    legacy = np.array(golden["linear_forecast"]) / golden["linear_multiplier"]
    np.testing.assert_allclose(forecast, legacy, rtol=1e-9)


def test_multiplier_was_a_defect(close, golden):
    predicted = np.array(golden["linear_test_predictions"])
    actual = close[-len(predicted) :]
    with_multiplier = rmse(actual, predicted)
    without_multiplier = rmse(actual, predicted / golden["linear_multiplier"])
    assert with_multiplier == pytest.approx(golden["linear_rmse"], abs=0.01)
    assert without_multiplier < 0.6 * with_multiplier


def test_legacy_advised_selling_although_it_predicted_growth(close, golden):
    assert np.mean(golden["linear_forecast"]) > close[-1]
    assert golden["decision"] == "SELL"
