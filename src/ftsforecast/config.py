"""Налаштування системи. Значення беруться зі змінних середовища, а не з коду."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _split(value: str) -> tuple[str, ...]:
    return tuple(item.strip().lower() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Незмінний набір параметрів, спільний для всіх модулів."""

    data_dir: Path = Path("data/samples")
    providers: tuple[str, ...] = ("csv", "yahoo")
    models: tuple[str, ...] = ("naive", "drift", "ets", "arima", "linear")
    history: int = 502
    holdout: float = 0.2
    windows: int = 40
    min_train: int = 120
    alpha: float = 0.05
    refit_every: int = 5
    max_horizon: int = 30
    cache_ttl: int = 900
    alphavantage_key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        """Зібрати налаштування зі змінних середовища з префіксом FTS_."""
        env = dict(os.environ if env is None else env)
        base = cls()
        return cls(
            data_dir=Path(env.get("FTS_DATA_DIR", str(base.data_dir))),
            providers=_split(env.get("FTS_PROVIDERS", ",".join(base.providers))),
            models=_split(env.get("FTS_MODELS", ",".join(base.models))),
            history=int(env.get("FTS_HISTORY", base.history)),
            holdout=float(env.get("FTS_HOLDOUT", base.holdout)),
            windows=int(env.get("FTS_WINDOWS", base.windows)),
            min_train=int(env.get("FTS_MIN_TRAIN", base.min_train)),
            alpha=float(env.get("FTS_ALPHA", base.alpha)),
            refit_every=int(env.get("FTS_REFIT_EVERY", base.refit_every)),
            max_horizon=int(env.get("FTS_MAX_HORIZON", base.max_horizon)),
            cache_ttl=int(env.get("FTS_CACHE_TTL", base.cache_ttl)),
            alphavantage_key=env.get("FTS_ALPHAVANTAGE_KEY", ""),
        )
