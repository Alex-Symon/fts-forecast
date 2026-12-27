"""Модуль моделей. Кожен файл каталогу імпортується і реєструє свої моделі."""

from importlib import import_module
from pkgutil import iter_modules

from .base import Forecaster, available_models, model_factory, register

for _module in iter_modules(__path__):
    import_module(f"{__name__}.{_module.name}")

__all__ = ["Forecaster", "available_models", "model_factory", "register"]
