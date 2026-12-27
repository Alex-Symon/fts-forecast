import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ftsforecast.config import Settings
from ftsforecast.domain import DataNotFound, PriceSeries
from ftsforecast.service import build_service
from ftsforecast.web import create_app

DATA = Path(__file__).parent / "data"
SAMPLES = Path(__file__).parents[1] / "data" / "samples"


@pytest.fixture(scope="session")
def close():
    return pd.read_csv(DATA / "gspc_2017_2018.csv", index_col="Date")[
        "Close"
    ].to_numpy()


@pytest.fixture(scope="session")
def golden():
    return json.loads((DATA / "legacy_golden.json").read_text())


@pytest.fixture(scope="session")
def settings():
    return Settings(
        data_dir=SAMPLES, providers=("csv",), models=("naive", "drift", "linear")
    )


@pytest.fixture(scope="session")
def service(settings):
    return build_service(settings)


@pytest.fixture()
def client(service):
    app = create_app(service)
    app.testing = True
    return app.test_client()


@pytest.fixture()
def random_walk():
    return 100 + np.cumsum(np.random.default_rng(7).normal(size=400))


class FakeProvider:
    """Джерело для тестів: повертає задані ряди або піднімає задані винятки."""

    def __init__(self, name, answer):
        self.name = name
        self.answer = answer
        self.calls = 0

    def load(self, ticker):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer is None:
            raise DataNotFound(ticker)
        return self.answer


@pytest.fixture()
def fake_provider():
    return FakeProvider


@pytest.fixture()
def series():
    dates = pd.bdate_range("2024-01-01", periods=5)
    return PriceSeries("TST", dates, np.arange(1.0, 6.0), "test")


@pytest.fixture()
def yahoo_http(monkeypatch, tmp_path):
    """Підміняє лише HTTP-відповідь Yahoo Finance; решту робить yfinance."""
    yfinance = pytest.importorskip("yfinance")
    yfinance.set_tz_cache_location(str(tmp_path))

    def answer_with(payload):
        def get(self, url, params=None, timeout=None):
            if isinstance(payload, Exception):
                raise payload
            return SimpleNamespace(
                text=json.dumps(payload),
                json=lambda: payload,
                raise_for_status=lambda: None,
                url=url,
                status_code=200,
            )

        monkeypatch.setattr(yfinance.data.YfData, "get", get)
        monkeypatch.setattr(yfinance.data.YfData, "cache_get", get)

    return answer_with
