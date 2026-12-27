"""Час відповіді початкової та оновленої систем на однакових даних.

Запуск: pip install "tensorflow>=2.20" && python experiments/timing.py
Вимірювання з увімкненою LSTM триває кілька хвилин.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import keras
import numpy as np
from legacy_defects import ROOT, Legacy

sys.path.insert(0, str(ROOT / "src"))

from ftsforecast.config import Settings  # noqa: E402
from ftsforecast.service import build_service  # noqa: E402
from ftsforecast.web import create_app  # noqa: E402


class Idle:
    """Мережа, яка нічого не обчислює: лишає час решти програми."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: None

    def predict(self, values):
        return np.zeros((len(values), 1))


def median(action, repeat=3):
    """Медіана часу; перший запуск – розігрів, його не враховано."""
    spent = []
    for _ in range(repeat + 1):
        start = time.perf_counter()
        action()
        spent.append(time.perf_counter() - start)
    return round(sorted(spent[1:])[repeat // 2], 3)


def client(models):
    """Новий застосунок із порожнім кешем."""
    settings = Settings(ROOT / "data/samples", ("csv",), models)
    return create_app(build_service(settings)).test_client()


def main():
    """Виміряти п'ять варіантів і зберегти результат."""
    page = "/forecast?ticker=GSPC&horizon=7"
    core, seconds = Settings.models, {}
    with tempfile.TemporaryDirectory() as folder:
        os.makedirs(f"{folder}/static")
        os.chdir(folder)
        legacy = Legacy()
        seconds["legacy"] = median(lambda: legacy.request("GSPC"))
        real, keras.models.Sequential = keras.models.Sequential, Idle
        seconds["legacy_without_lstm"] = median(lambda: legacy.request("GSPC"))
        keras.models.Sequential = real
        os.chdir(ROOT)
    seconds["new"] = median(lambda: client(core).get(page))
    cached = client(core)
    seconds["new_repeated"] = median(lambda: cached.get(page))
    seconds["new_with_lstm"] = median(lambda: client((*core, "lstm")).get(page))
    text = json.dumps(seconds, indent=1)
    Path(__file__).with_name("results_timing.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
