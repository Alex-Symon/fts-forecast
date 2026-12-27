"""Командний рядок: python -m ftsforecast.cli GSPC --horizon 7."""

from __future__ import annotations

import argparse
import json

from .domain import ForecastError
from .service import build_service
from .web.serializers import to_dict


def main(argv: list[str] | None = None) -> int:
    """Вивести прогноз у форматі JSON."""
    parser = argparse.ArgumentParser(description="Прогноз фінансового часового ряду")
    parser.add_argument("ticker")
    parser.add_argument("--horizon", type=int, default=7)
    options = parser.parse_args(argv)
    try:
        result = build_service().forecast(options.ticker, options.horizon)
    except ForecastError as error:
        parser.exit(1, f"Помилка: {error or type(error).__name__}\n")
    print(json.dumps(to_dict(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
