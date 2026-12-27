"""Експеримент: автоматичний вибір моделі проти фіксованих моделей.

Ціни: S&P 500, NASDAQ Composite та нафта WTI з пакета arch; по 10 неперекривних
відрізків із 502 спостережень. Контрольна група: індекс волатильності VIX, який
повертається до середнього, і щомісячний базовий індекс споживчих цін США зі
стійким трендом. Для кожного відрізка модель обирають на перших 80 % даних, а
похибку рахують на останніх 20 %.

Запуск: pip install arch && python experiments/compare_models.py
"""

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from ftsforecast.evaluation import interval_bounds, rmse  # noqa: E402
from ftsforecast.models import model_factory  # noqa: E402
from ftsforecast.selection import ModelSelector  # noqa: E402

MODELS = ("naive", "drift", "ets", "arima", "linear")
LENGTH, SEGMENTS, HORIZONS = 502, 10, (1, 7)


def load(group):
    from arch.data import core_cpi, nasdaq, sp500, vix, wti

    if group == "control":
        return {
            "VIX": vix.load().iloc[:, 0].dropna(),
            "Core CPI": core_cpi.load().iloc[:, 0].dropna(),
        }
    return {
        "S&P 500": sp500.load()["Close"].dropna(),
        "NASDAQ": nasdaq.load()["Close"].dropna(),
        "WTI": wti.load().iloc[:, 0].dropna(),
    }


def run(task):
    asset, start, end, close, horizon = task
    selector = ModelSelector({name: model_factory(name) for name in MODELS})
    windows = int(LENGTH * 0.2) // horizon
    report = selector.select(close[: LENGTH - windows * horizon], horizon)
    errors = {}
    for name in MODELS:
        result = selector.validate(name, close, horizon, windows)
        errors[name] = rmse(result.actual, result.predicted)
        if name == "linear":
            errors["linear_x1.04"] = rmse(result.actual, result.predicted * 1.04)
    # Інтервал 80 % будуємо за вікнами валідації, а перевіряємо на відкладених
    development = close[: LENGTH - windows * horizon]
    known = selector.validate(report.chosen, development, horizon, report.windows)
    unseen = selector.validate(report.chosen, close, horizon, windows).relative_errors
    low, high = interval_bounds(known.relative_errors)
    covered = float(np.mean((unseen >= low) & (unseen <= high)))
    return {
        "asset": asset,
        "start": start,
        "end": end,
        "horizon": horizon,
        "chosen": report.chosen,
        "best_by_error": report.best_by_error,
        "fallback": report.fallback,
        "holdout_rmse": errors,
        "interval_coverage": covered,
    }


def main(group):
    tasks = []
    for asset, series in load(group).items():
        segments = min(SEGMENTS, len(series) // LENGTH)
        series = series.iloc[-LENGTH * segments :]
        for index in range(segments):
            part = series.iloc[index * LENGTH : (index + 1) * LENGTH]
            for horizon in HORIZONS:
                tasks.append(
                    (
                        asset,
                        str(part.index[0].date()),
                        str(part.index[-1].date()),
                        part.to_numpy(float),
                        horizon,
                    )
                )
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(run, tasks))
    summary = {"configurations": len(rows)}
    for horizon in (*HORIZONS, "all"):
        chosen = [row for row in rows if horizon in (row["horizon"], "all")]
        ratio = {
            name: np.array(
                [
                    row["holdout_rmse"][name] / row["holdout_rmse"]["naive"]
                    for row in chosen
                ]
            )
            for name in (*MODELS, "linear_x1.04")
        }
        ratio["auto"] = np.array(
            [
                row["holdout_rmse"][row["chosen"]] / row["holdout_rmse"]["naive"]
                for row in chosen
            ]
        )
        ratio["auto_without_test"] = np.array(
            [
                row["holdout_rmse"][row["best_by_error"]] / row["holdout_rmse"]["naive"]
                for row in chosen
            ]
        )
        summary[str(horizon)] = {
            name: {
                "geo_mean_ratio": float(np.exp(np.log(values).mean())),
                "worst": float(values.max()),
                "better_than_naive": int((values < 1 - 1e-9).sum()),
                "p_auto_better": (
                    None
                    if np.allclose(values, ratio["auto"])
                    else float(
                        wilcoxon(
                            np.log(ratio["auto"]), np.log(values), alternative="less"
                        ).pvalue
                    )
                ),
            }
            for name, values in ratio.items()
        }
    summary["interval_coverage"] = {
        str(horizon): float(
            np.mean(
                [row["interval_coverage"] for row in rows if row["horizon"] == horizon]
            )
        )
        for horizon in HORIZONS
    }
    summary["fallbacks"] = sum(row["fallback"] for row in rows)
    summary["chosen"] = {
        name: sum(row["chosen"] == name for row in rows) for name in MODELS
    }
    summary["best_by_error"] = {
        name: sum(row["best_by_error"] == name for row in rows) for name in MODELS
    }
    output = Path(__file__).with_name(f"results_{group}.json")
    output.write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    for name in ("prices", "control"):
        main(name)
