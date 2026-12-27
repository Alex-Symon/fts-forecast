import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from ftsforecast import cli
from ftsforecast.domain import PriceSeries, ProviderError
from ftsforecast.service import ForecastService
from ftsforecast.web import create_app


def test_health_and_models(client):
    assert client.get("/api/v1/health").json == {"status": "ok"}
    assert set(client.get("/api/v1/models").json) == {"naive", "drift", "linear"}


def test_forecast_api(client):
    response = client.get("/api/v1/forecast?ticker=gspc&horizon=5")
    body = response.json
    assert response.status_code == 200
    assert body["ticker"] == "GSPC"
    assert len(body["forecast"]) == 5
    assert all(point["lower"] <= point["upper"] for point in body["forecast"])
    assert body["last"]["date"] == "2018-12-31"
    assert list(body)[:3] == ["ticker", "source", "horizon"]
    assert body["outlook"] in response.text


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("ticker=../etc/passwd", 400),
        ("ticker=..%2FPWNED", 400),
        ("ticker=", 400),
        ("ticker=GSPC&horizon=0", 400),
        ("ticker=GSPC&horizon=31", 400),
        ("ticker=GSPC&horizon=abc", 400),
        ("ticker=NOPE", 404),
    ],
)
def test_api_rejects_bad_requests(client, query, status):
    response = client.get(f"/api/v1/forecast?{query}")
    assert response.status_code == status
    assert response.json["error"]


def test_outlook_depends_on_interval(service):
    result = service.forecast("GSPC", 5)
    assert result.outlook == "невизначено"
    higher = dataclasses.replace(result, lower=result.lower + 1000)
    lower = dataclasses.replace(result, upper=result.upper - 1000)
    assert (higher.outlook, lower.outlook) == ("зростання", "зниження")


def series_of(values):
    return PriceSeries(
        "TST", pd.bdate_range("2020-01-01", periods=len(values)), values, "test"
    )


def test_constant_series_gives_valid_json(settings, service, fake_provider):
    flat = ForecastService(
        fake_provider("x", series_of(np.full(502, 5.0))), service._selector, settings
    )
    response = (
        create_app(flat).test_client().get("/api/v1/forecast?ticker=TST&horizon=5")
    )
    assert response.status_code == 200
    json.loads(
        response.text,
        parse_constant=lambda name: pytest.fail(f"некоректний JSON: {name}"),
    )
    page = create_app(flat).test_client().get("/forecast?ticker=TST&horizon=5")
    assert page.status_code == 200


def test_result_is_recomputed_when_last_price_changes(
    settings, service, fake_provider, random_walk
):
    """Протягом торгового дня остання ціна змінюється, а дата – ні."""
    provider = fake_provider("x", series_of(random_walk))
    live = ForecastService(provider, service._selector, settings)
    before = live.forecast("TST", 5).last_close
    updated = random_walk.copy()
    updated[-1] += 10
    provider.answer = series_of(updated)
    assert live.forecast("TST", 5).last_close == pytest.approx(before + 10)


def test_provider_failure_is_reported_as_502(settings, service, fake_provider):
    broken = ForecastService(
        fake_provider("x", ProviderError("secret detail")), service._selector, settings
    )
    response = create_app(broken).test_client().get("/api/v1/forecast?ticker=GSPC")
    assert response.status_code == 502
    assert "secret" not in response.text


def test_pages(client):
    assert "Прогноз ціни активу" in client.get("/").text
    page = client.get("/forecast?ticker=GSPC&horizon=7")
    assert page.status_code == 200
    assert "<svg" in page.text
    assert "не є інвестиційною порадою" in page.text
    assert client.get("/forecast?ticker=NOPE").status_code == 404


def test_legacy_route_still_works(client):
    response = client.post("/insertintotable", data={"nm": "GSPC"})
    assert response.status_code == 303
    assert "/forecast?ticker=GSPC" in response.location


def test_parallel_users_get_their_own_charts(service):
    app = create_app(service)

    def page(ticker):
        return app.test_client().get(f"/forecast?ticker={ticker}&horizon=5").text

    with ThreadPoolExecutor(4) as pool:
        pages = list(pool.map(page, ["GSPC", "IXIC", "WTI"] * 2))
    for ticker, text in zip(["GSPC", "IXIC", "WTI"] * 2, pages, strict=True):
        assert f"<h1>{ticker}:" in text
    assert pages[0].split("<svg")[1][:3000] != pages[1].split("<svg")[1][:3000]


def test_cli(monkeypatch, service, capsys):
    monkeypatch.setattr(cli, "build_service", lambda: service)
    assert cli.main(["GSPC", "--horizon", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["horizon"] == 5
    with pytest.raises(SystemExit):
        cli.main(["NOPE"])
