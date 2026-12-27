"""Перетворення результату прогнозу на JSON-сумісний словник."""

from __future__ import annotations

from dataclasses import asdict

from ..domain import ForecastResult


def to_dict(result: ForecastResult) -> dict:
    """Структура відповіді REST API версії 1."""
    points = zip(result.dates, result.values, result.lower, result.upper, strict=True)
    return {
        "ticker": result.ticker,
        "source": result.source,
        "horizon": result.horizon,
        "last": {
            "date": result.last_date.date().isoformat(),
            "close": result.last_close,
        },
        "outlook": result.outlook,
        "selection": {
            "chosen": result.report.chosen,
            "best_by_error": result.report.best_by_error,
            "fallback": result.report.fallback,
            "windows": result.report.windows,
            "scores": [asdict(score) for score in result.report.scores],
        },
        "holdout": {
            "rmse": result.holdout_rmse,
            "naive_rmse": result.holdout_naive_rmse,
        },
        "forecast": [
            {
                "date": date.date().isoformat(),
                "value": round(float(value), 4),
                "lower": round(float(low), 4),
                "upper": round(float(high), 4),
            }
            for date, value, low, high in points
        ],
    }
