import numpy as np
import pytest

from ftsforecast.models import Forecaster, available_models, model_factory, register

CORE = ["naive", "drift", "ets", "arima", "linear"]


@pytest.mark.parametrize("name", CORE)
def test_forecast_shape(name, random_walk):
    model = model_factory(name)().fit(random_walk)
    assert model.predict(random_walk, 10).shape == (10,)


@pytest.mark.parametrize("name", CORE)
def test_model_ignores_values_after_origin(name, random_walk):
    """Зміна майбутнього не впливає на прогноз: витоку даних немає."""
    changed = random_walk.copy()
    changed[300:] += 1000
    first = model_factory(name)().fit(random_walk[:300]).predict(random_walk[:300], 5)
    second = model_factory(name)().fit(changed[:300]).predict(changed[:300], 5)
    np.testing.assert_array_equal(first, second)


def test_naive_and_drift_values():
    history = np.array([1.0, 2.0, 3.0])
    assert model_factory("naive")().fit(history).predict(history, 2).tolist() == [
        3.0,
        3.0,
    ]
    assert model_factory("drift")().fit(history).predict(history, 2).tolist() == [
        4.0,
        5.0,
    ]


def test_predict_validates_input_and_output(random_walk):
    with pytest.raises(ValueError):
        model_factory("naive")().predict(random_walk, 0)

    class Broken(Forecaster):
        name, title = "broken", "Broken"

        def fit(self, history):
            return self

        def _predict(self, history, horizon):
            return np.full(horizon, np.nan)

    with pytest.raises(ArithmeticError):
        Broken().fit(random_walk).predict(random_walk, 2)


def test_arima_requires_fit(random_walk):
    with pytest.raises(RuntimeError):
        model_factory("arima")().predict(random_walk, 1)


def test_new_model_is_added_without_changing_existing_code(random_walk):
    @register
    class Median(Forecaster):
        name, title = "median-test", "Медіана"

        def fit(self, history):
            return self

        def _predict(self, history, horizon):
            return np.full(horizon, np.median(history[-5:]))

    assert "median-test" in available_models()
    assert model_factory("median-test")().fit(random_walk).predict(
        random_walk, 3
    ).shape == (3,)
    with pytest.raises(ValueError):
        register(Median)
    with pytest.raises(ValueError):
        model_factory("missing")


@pytest.mark.lstm
def test_lstm_scaling_uses_only_history(random_walk):
    pytest.importorskip("keras")
    with pytest.raises(RuntimeError):
        model_factory("lstm")().predict(random_walk, 1)
    model = model_factory("lstm", epochs=1)().fit(random_walk[:200])
    assert model._low == random_walk[:200].min()
    assert model.predict(random_walk[:200], 3).shape == (3,)
