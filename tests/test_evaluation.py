import numpy as np
import pytest

from ftsforecast.domain import InvalidRequest
from ftsforecast.evaluation import (
    diebold_mariano,
    direction_accuracy,
    interval_bounds,
    mae,
    rmse,
    walk_forward,
)
from ftsforecast.models import Forecaster, model_factory
from ftsforecast.selection import ModelSelector


def test_metrics():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert mae([0, 0], [3, 4]) == 3.5


def test_interval_bounds_use_ranks():
    """Для 39 вікон межі 80 % – це 4-те найменше і 4-те найбільше значення."""
    errors = np.arange(1.0, 40.0).reshape(-1, 1)
    assert interval_bounds(errors).ravel() == pytest.approx([4.0, 36.0])


def test_direction_accuracy():
    last = np.array([1.0, 1.0])
    actual = np.array([[2.0], [0.0]])
    assert direction_accuracy(last, actual, np.array([[3.0], [2.0]])) == 0.5
    assert direction_accuracy(last, actual, np.array([[1.0], [1.0]])) is None


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(1)
    base = rng.uniform(1, 2, 50)
    assert diebold_mariano(base, base - rng.uniform(0.2, 0.4, 50)) < 0.001
    assert diebold_mariano(base, base + 0.1 * rng.normal(size=50) + 0.5) > 0.99
    assert diebold_mariano(base, base) == 1.0


def test_walk_forward_windows_do_not_overlap():
    series = np.arange(20.0)
    result = walk_forward(model_factory("naive"), series, horizon=3, windows=4)
    assert result.actual.ravel().tolist() == list(range(8, 20))
    assert result.last.tolist() == [7.0, 10.0, 13.0, 16.0]


def test_walk_forward_never_passes_the_future():
    seen = []

    class Spy(Forecaster):
        name, title = "spy", "Spy"

        def fit(self, history):
            seen.append(("fit", len(history)))
            return self

        def _predict(self, history, horizon):
            seen.append(("predict", len(history)))
            return np.zeros(horizon)

    walk_forward(Spy, np.arange(20.0), horizon=5, windows=2, refit_every=2)
    assert seen == [("fit", 10), ("predict", 10), ("predict", 15)]


def test_walk_forward_needs_enough_data():
    with pytest.raises(ValueError):
        walk_forward(model_factory("naive"), np.arange(5.0), horizon=5, windows=1)


def selector(*names, **options):
    return ModelSelector({name: model_factory(name) for name in names}, **options)


def test_selector_accepts_model_that_beats_naive():
    rng = np.random.default_rng(3)
    trend = 100 + 0.5 * np.arange(400) + rng.normal(scale=0.3, size=400)
    report = selector("naive", "drift").select(trend, horizon=5)
    assert report.chosen == "drift"
    assert not report.fallback


def test_selector_falls_back_on_random_walk(random_walk):
    report = selector("naive", "drift", "linear").select(random_walk, horizon=5)
    assert report.chosen == "naive"


@pytest.mark.parametrize(
    "failure", [ArithmeticError("не збіглася"), ImportError("tensorflow")]
)
def test_selector_skips_failed_model(random_walk, failure):
    """Модель, яку не вдалося навчити або для якої немає пакета, вилучається."""

    class Failing(Forecaster):
        name, title = "failing", "Failing"

        def fit(self, history):
            raise failure

        def _predict(self, history, horizon):
            return history[:horizon]

    candidates = {"naive": model_factory("naive"), "failing": Failing}
    report = ModelSelector(candidates).select(random_walk, 5)
    assert [score.name for score in report.scores] == ["naive"]


def test_selector_checks_configuration():
    with pytest.raises(ValueError):
        selector("drift")
    with pytest.raises(InvalidRequest):
        selector("naive").select(np.arange(130.0), horizon=5)
