"""Інтелектуальне ядро: автоматичний вибір моделі прогнозування."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

import numpy as np

from .domain import InvalidRequest, ModelScore, SelectionReport
from .evaluation import (
    WalkForwardResult,
    diebold_mariano,
    direction_accuracy,
    mae,
    rmse,
    walk_forward,
)
from .models import Forecaster

log = logging.getLogger(__name__)
BASELINE = "naive"
Factory = Callable[[], Forecaster]


class ModelSelector:
    """Обирає модель за похибкою на walk-forward валідації.

    Модель приймається, лише якщо її перевага над наївним прогнозом статистично
    значуща; інакше повертається наївний прогноз.
    """

    def __init__(
        self,
        candidates: Mapping[str, Factory],
        *,
        windows: int = 40,
        min_train: int = 120,
        alpha: float = 0.05,
        refit_every: int = 5,
    ) -> None:
        if BASELINE not in candidates:
            raise ValueError("Серед кандидатів має бути наївний прогноз")
        self._candidates = dict(candidates)
        self._windows = windows
        self._min_train = min_train
        self._alpha = alpha
        self._refit_every = refit_every

    def factory(self, name: str) -> Factory:
        """Фабрика моделі-кандидата за назвою."""
        return self._candidates[name]

    def validate(
        self, name: str, series: np.ndarray, horizon: int, windows: int
    ) -> WalkForwardResult:
        """Запустити walk-forward для однієї моделі."""
        return walk_forward(
            self._candidates[name], series, horizon, windows, self._refit_every
        )

    def select(self, series: np.ndarray, horizon: int) -> SelectionReport:
        """Порівняти всіх кандидатів і повернути звіт про вибір."""
        windows = min(self._windows, (len(series) - self._min_train) // horizon)
        if windows < 5:
            raise InvalidRequest("Замало даних для надійного вибору моделі")
        results: dict[str, WalkForwardResult] = {}
        for name in self._candidates:
            try:
                results[name] = self.validate(name, series, horizon, windows)
            except (ArithmeticError, ImportError, ValueError) as error:
                log.warning("Модель %s вилучено: %s", name, error)
        base = results[BASELINE]
        scores = tuple(
            sorted(
                (self._score(name, result, base) for name, result in results.items()),
                key=lambda score: score.rmse,
            )
        )
        best = scores[0]
        threshold = self._alpha / max(1, len(scores) - 1)  # поправка Бонферроні
        accepted = best.p_value is not None and best.p_value < threshold
        return SelectionReport(
            chosen=best.name if accepted else BASELINE,
            best_by_error=best.name,
            fallback=best.name != BASELINE and not accepted,
            windows=windows,
            scores=scores,
        )

    def _score(
        self, name: str, result: WalkForwardResult, base: WalkForwardResult
    ) -> ModelScore:
        error = rmse(result.actual, result.predicted)
        base_error = rmse(base.actual, base.predicted)
        return ModelScore(
            name=name,
            title=self._candidates[name]().title,
            rmse=error,
            mae=mae(result.actual, result.predicted),
            rel_rmse=error / base_error if base_error else None,
            direction=direction_accuracy(result.last, result.actual, result.predicted),
            p_value=(
                None
                if name == BASELINE
                else diebold_mariano(base.window_losses, result.window_losses)
            ),
        )
