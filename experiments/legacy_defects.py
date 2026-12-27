"""Перевірка недоліків початкової системи, перелічених у пояснювальній записці.

Код legacy/main.py запускається без змін. Підмінено лише зовнішні сервіси, а
котирування беруться з data/samples/GSPC.csv (останні 502 дні, 2017–2018 рр.).

Запуск: pip install "tensorflow>=2.20" && python experiments/legacy_defects.py
"""

import ast
import contextlib
import datetime
import hashlib
import io
import json
import os
import sys
import tempfile
import textwrap
import types
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45, 46)
PRICES = pd.read_csv(ROOT / "data/samples/GSPC.csv", index_col="Date", parse_dates=True)
PRICES = PRICES.iloc[-502:]


def load_legacy():
    """Імпортувати початкову систему, підмінивши зовнішні сервіси."""

    def stub(name, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        sys.modules[name] = module

    stub("tweepy")
    stub("preprocessor")
    stub("textblob", TextBlob=object)
    stub("nltk", download=lambda *args: True)
    stub("alpha_vantage")
    stub("alpha_vantage.timeseries", TimeSeries=object)
    stub("yfinance", download=lambda *args, **kwargs: PRICES.copy())
    sys.path.insert(0, str(ROOT / "legacy"))
    import main

    return main


def quiet(function, *args, **kwargs):
    """Викликати функцію без друку в консоль."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class Legacy:
    """Обгортка, що надсилає запити й запам'ятовує дані, передані в шаблон."""

    def __init__(self):
        self.module = load_legacy()
        self.context = {}
        self.module.render_template = self._remember
        self.client = self.module.app.test_client()

    def _remember(self, template, **values):
        self.context = {"template": template, **values}
        return template

    def request(self, ticker, answer=None):
        """Запит прогнозу; answer – що повертає підмінений yfinance."""

        def download(*args, **kwargs):
            if isinstance(answer, Exception):
                raise answer
            return (PRICES if answer is None else answer).copy()

        self.module.yf.download = download
        with contextlib.redirect_stderr(io.StringIO()):
            return quiet(self.client.post, "/insertintotable", data={"nm": ticker})


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def lstm_variants(legacy):
    """RMSE функції LSTM_ALGO: як є, з виправленим стовпцем, без витоку даних."""
    source = (ROOT / "legacy/main.py").read_text(encoding="utf-8")
    node = next(
        item
        for item in ast.walk(ast.parse(source))
        if isinstance(item, ast.FunctionDef) and item.name == "LSTM_ALGO"
    )
    lines = source.splitlines()[node.lineno - 1 : node.end_lineno]
    as_is = textwrap.dedent("\n".join(lines))
    close = as_is.replace("df.iloc[:,4:5].values", "df[['Close']].values").replace(
        "dataset_test.iloc[:,4:5].values", "dataset_test[['Close']].values"
    )
    clean = close.replace("training_set=df[[", "training_set=dataset_train[[")
    assert len({as_is, close, clean}) == 3

    table = PRICES.reset_index()
    table.insert(0, "Code", "GSPC")
    outcome = {"column": table.columns[4]}
    for name, code in {"as_is": as_is, "close": close, "close_no_leak": clean}.items():
        errors = []
        for seed in SEEDS:
            keras.utils.set_random_seed(seed)
            scope = {**vars(legacy.module), "quote": "GSPC"}
            exec(code, scope)  # виконуємо код початкової системи
            errors.append(float(quiet(scope["LSTM_ALGO"], table.copy())[1]))
        outcome[name] = {"runs": errors, "mean": float(np.mean(errors))}
    return outcome


def linear_effect():
    """Регресія на ціну 7 днів тому: з множником 1,04 і без нього."""
    from sklearn.linear_model import LinearRegression

    close = PRICES["Close"].to_numpy()
    train = int(0.8 * len(close))
    inputs, targets = close[:-7].reshape(-1, 1), close[7:]
    model = LinearRegression().fit(inputs[:train], targets[:train])
    predicted = model.predict(inputs[train:])
    future = model.predict(close[-7:].reshape(-1, 1))
    return {
        "rmse_with_multiplier": rmse(targets[train:], predicted * 1.04),
        "rmse_without_multiplier": rmse(targets[train:], predicted),
        "rmse_naive": rmse(targets[train:], inputs[train:, 0]),
        "mean_forecast_with_multiplier": float((future * 1.04).mean()),
        "mean_forecast_without_multiplier": float(future.mean()),
        "last_close": float(close[-1]),
    }


def first_request(legacy, facts):
    """Звичайний запит: похибки, порада, дата «завтрашнього» прогнозу ARIMA."""
    keras.utils.set_random_seed(42)
    plotted = {}
    original = legacy.module.plt.plot

    def plot(values, *args, **kwargs):
        plotted.setdefault(kwargs.get("label"), []).append(np.ravel(values))
        return original(values, *args, **kwargs)

    legacy.module.plt.plot = plot
    response = legacy.request("GSPC")
    legacy.module.plt.plot = original
    context, close = legacy.context, PRICES["Close"].to_numpy()
    train = int(0.8 * len(close))
    arima = plotted["Predicted Price"][0]
    position = int(np.argmin(np.abs(arima - context["arima_pred"])))
    facts["request"] = {
        "status": response.status_code,
        "template_variables": len(context) - 1,
        "rmse_arima": float(context["error_arima"]),
        "rmse_lstm": float(context["error_lstm"]),
        "rmse_naive": rmse(close[train:], close[train - 1 : -1]),
        "decision": context["decision"],
        "mean_linear_forecast": float(np.mean(context["forecast_set"])),
        "arima_tomorrow_is_for": str(PRICES.index[train + position].date()),
        "last_date": str(PRICES.index[-1].date()),
    }


def reliability(legacy, facts):
    """Поведінка на незвичних, але можливих даних і запитах."""
    modern = PRICES.drop(columns="Adj Close")
    modern.columns = pd.MultiIndex.from_product([modern.columns, ["GSPC"]])
    gap = PRICES.copy()
    gap.iloc[100] = np.nan
    facts["yfinance_format_status"] = legacy.request("NEW", modern).status_code
    facts["missing_row_status"] = legacy.request("GAP", gap).status_code

    legacy.request("AAPL", ConnectionError("немає мережі"))
    facts["outage_shown_as_not_found"] = bool(legacy.context.get("not_found"))

    class LeapDay(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2028, 2, 29)

    legacy.module.datetime = LeapDay
    legacy.request("GSPC")
    legacy.module.datetime = datetime.datetime
    facts["leap_day_shown_as_not_found"] = bool(legacy.context.get("not_found"))

    legacy.request("../OUTSIDE")
    facts["file_written_outside"] = Path("../OUTSIDE.csv").is_file()

    def chart():
        return hashlib.md5(Path("static/ARIMA.png").read_bytes()).hexdigest()

    legacy.request("USER1")
    first = chart()
    legacy.request("USER2", PRICES * 2)
    facts["chart_overwritten"] = first != chart()


def main():
    facts = {}
    with tempfile.TemporaryDirectory() as folder:
        os.makedirs(f"{folder}/app/static")
        os.chdir(f"{folder}/app")
        legacy = Legacy()
        first_request(legacy, facts)
        facts["linear"] = linear_effect()
        facts["lstm"] = lstm_variants(legacy)
        reliability(legacy, facts)
        os.chdir(ROOT)
    output = Path(__file__).with_name("results_legacy.json")
    text = json.dumps(facts, ensure_ascii=False, indent=1)
    output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
