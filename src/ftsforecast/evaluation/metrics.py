"""Метрики точності та статистичний тест переваги."""

from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Корінь середньоквадратичної похибки."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Середня абсолютна похибка."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def direction_accuracy(
    last: np.ndarray, actual: np.ndarray, predicted: np.ndarray
) -> float | None:
    """Частка вікон із правильно вгаданим напрямом; None, якщо модель не дає напряму."""
    expected = np.sign(predicted[:, -1] - last)
    if not expected.any():
        return None
    return float(np.mean(expected == np.sign(actual[:, -1] - last)))


def interval_bounds(errors: np.ndarray, coverage: float = 0.8) -> np.ndarray:
    """Нижня й верхня межі похибки для кожного кроку прогнозу.

    Метод "weibull" не занижує ширину інтервалу за малої кількості вікон.
    """
    tail = (1 - coverage) / 2
    return np.quantile(errors, (tail, 1 - tail), axis=0, method="weibull")


def diebold_mariano(loss_base: np.ndarray, loss_model: np.ndarray) -> float:
    """Однобічне p-значення для H1: втрати моделі менші за втрати базового прогнозу.

    Вікна не перекриваються, тому довгострокову дисперсію оцінено без
    автоковаріацій; застосовано поправку Гарві на малу вибірку.
    """
    diff = np.asarray(loss_base, float) - np.asarray(loss_model, float)
    count = len(diff)
    variance = float(np.var(diff))
    if count < 2 or variance == 0.0:
        return 1.0
    statistic = diff.mean() / np.sqrt(variance / count) * np.sqrt((count - 1) / count)
    return float(stats.t.sf(statistic, df=count - 1))
