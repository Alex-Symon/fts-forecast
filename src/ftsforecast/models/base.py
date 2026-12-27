"""Базовий клас і реєстр моделей прогнозування."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

import numpy as np


class Forecaster(ABC):
    """Стратегія прогнозування.

    fit() навчає модель лише на переданій історії, predict() будує прогноз від
    останньої точки історії. Майбутніх значень модель не отримує.
    """

    name: ClassVar[str]
    title: ClassVar[str]

    @abstractmethod
    def fit(self, history: np.ndarray) -> "Forecaster":
        """Оцінити параметри за історією."""

    @abstractmethod
    def _predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Побудувати прогноз; викликається з predict()."""

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Шаблонний метод: перевірка входу, прогноз, перевірка результату."""
        if horizon < 1:
            raise ValueError("Горизонт має бути додатним")
        values = np.asarray(self._predict(np.asarray(history, float), horizon), float)
        if values.shape != (horizon,) or not np.isfinite(values).all():
            raise ArithmeticError(f"{self.name}: некоректний прогноз")
        return values


_REGISTRY: dict[str, type[Forecaster]] = {}


def register(cls: type[Forecaster]) -> type[Forecaster]:
    """Декоратор: додає клас моделі до реєстру."""
    if cls.name in _REGISTRY:
        raise ValueError(f"Модель {cls.name} вже зареєстрована")
    _REGISTRY[cls.name] = cls
    return cls


def available_models() -> dict[str, str]:
    """Назви всіх зареєстрованих моделей."""
    return {name: cls.title for name, cls in _REGISTRY.items()}


def model_factory(name: str, **params: object) -> Callable[[], Forecaster]:
    """Фабрика, що створює нові незалежні екземпляри моделі за її назвою."""
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Невідома модель: {name}") from None
    return lambda: cls(**params)
