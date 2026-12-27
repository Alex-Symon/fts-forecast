import io

import numpy as np
import pandas as pd
import pytest

from ftsforecast.config import Settings
from ftsforecast.data import build_provider, frame_to_series
from ftsforecast.data.providers import (
    AlphaVantageProvider,
    CachedProvider,
    CsvProvider,
    FallbackProvider,
    YahooProvider,
)
from ftsforecast.domain import DataNotFound, PriceSeries, ProviderError


def quotes(columns=("Close", "Volume")):
    index = pd.bdate_range("2024-01-01", periods=3, name="Date")
    return pd.DataFrame([[1.0, 5], [2.0, 6], [3.0, 7]], index=index, columns=columns)


def test_two_level_columns_are_flattened():
    """Саме цей формат yfinance зупиняв початкову систему."""
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL"]])
    assert frame_to_series(quotes(columns), "AAPL", "t").close.tolist() == [
        1.0,
        2.0,
        3.0,
    ]


def test_yahoo_adapter_translates_failures():
    def broken(ticker):
        raise ConnectionError("offline")

    with pytest.raises(ProviderError):
        YahooProvider(broken).load("AAPL")
    with pytest.raises(DataNotFound):
        YahooProvider(lambda ticker: pd.DataFrame()).load("AAPL")


def test_yahoo_answer_passes_through_real_library(yahoo_http):
    """Відповідь сервера підмінено, а розбирає її справжня бібліотека yfinance."""
    yahoo_http(YAHOO_CHART)
    series = YahooProvider().load("AAPL")
    assert series.close.tolist() == [184.0, 183.0, 185.5]
    assert [str(day.date()) for day in series.dates] == [
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
    ]
    assert series.dates.tz is None


def test_yahoo_unknown_ticker_and_outage_are_distinguished(yahoo_http):
    yahoo_http(
        {
            "chart": {
                "result": None,
                "error": {"code": "Not Found", "description": "No data found"},
            }
        }
    )
    with pytest.raises(DataNotFound):
        YahooProvider().load("NOPE")
    yahoo_http(ConnectionError("offline"))
    with pytest.raises(ProviderError):
        YahooProvider().load("AAPL")


YAHOO_CHART = {
    "chart": {
        "result": [
            {
                "meta": {
                    "currency": "USD",
                    "symbol": "AAPL",
                    "instrumentType": "EQUITY",
                    "exchangeName": "NMS",
                    "timezone": "EST",
                    "gmtoffset": -18000,
                    "exchangeTimezoneName": "America/New_York",
                    "priceHint": 2,
                    "dataGranularity": "1d",
                    "range": "5y",
                    "validRanges": [
                        "1d",
                        "5d",
                        "1mo",
                        "3mo",
                        "6mo",
                        "1y",
                        "2y",
                        "5y",
                        "10y",
                        "ytd",
                        "max",
                    ],
                },
                "timestamp": [1704292200, 1704378600, 1704465000],
                "indicators": {
                    "quote": [
                        {
                            "open": [184.2, 182.1, 181.9],
                            "high": [185.8, 183.0, 186.0],
                            "low": [183.4, 180.8, 180.1],
                            "close": [184.0, 183.0, 185.5],
                            "volume": [58414500, 71983600, 62303300],
                        }
                    ],
                    "adjclose": [{"adjclose": [184.0, 183.0, 185.5]}],
                },
            }
        ],
        "error": None,
    }
}


def test_alpha_vantage_adapter():
    frame = pd.DataFrame(
        {"timestamp": ["2024-01-03", "2024-01-02"], "close": [2.0, 1.0]}
    )
    series = AlphaVantageProvider("key", lambda url: frame).load("IBM")
    assert series.close.tolist() == [1.0, 2.0]


def test_alpha_vantage_hides_key_in_errors():
    def broken(url):
        raise OSError(url)

    with pytest.raises(ProviderError) as error:
        AlphaVantageProvider("SECRET", broken).load("IBM")
    assert "SECRET" not in str(error.value)
    with pytest.raises(ProviderError):
        AlphaVantageProvider("").load("IBM")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ('{\n"Error Message": "Invalid API call"\n}', DataNotFound),
        ('{\n"Information": "outputsize=full is a premium feature"\n}', ProviderError),
    ],
)
def test_alpha_vantage_refusals(message, expected):
    provider = AlphaVantageProvider(
        "key", lambda url: pd.read_csv(io.StringIO(message))
    )
    with pytest.raises(expected):
        provider.load("IBM")


def test_csv_provider_blocks_path_traversal(tmp_path):
    (tmp_path / "secret.csv").write_text("Date,Close\n2024-01-01,1\n")
    inner = tmp_path / "data"
    inner.mkdir()
    with pytest.raises(DataNotFound):
        CsvProvider(inner).load("../secret")


def test_frame_normalisation_sorts_and_drops_gaps():
    frame = pd.DataFrame(
        {"Close": [3.0, None, 1.0]}, index=["2024-01-03", "2024-01-02", "2024-01-01"]
    )
    assert frame_to_series(frame, "X", "t").close.tolist() == [1.0, 3.0]
    with pytest.raises(ProviderError):
        frame_to_series(frame.rename(columns={"Close": "Price"}), "X", "t")
    with pytest.raises(ProviderError):
        frame_to_series(frame.iloc[1:2], "X", "t")


def test_fallback_uses_next_source(fake_provider, series):
    first, second = fake_provider("a", ProviderError("down")), fake_provider(
        "b", series
    )
    assert FallbackProvider([first, second]).load("TST") is series
    assert first.calls == 1


def test_fallback_reports_reason(fake_provider):
    with pytest.raises(ProviderError):
        FallbackProvider(
            [fake_provider("a", ProviderError("down")), fake_provider("b", None)]
        ).load("X")
    with pytest.raises(DataNotFound):
        FallbackProvider([fake_provider("a", None)]).load("X")
    with pytest.raises(ValueError):
        FallbackProvider([])


def test_cache_expires(fake_provider, series):
    now = [0.0]
    inner = fake_provider("a", series)
    cached = CachedProvider(inner, ttl=10, clock=lambda: now[0])
    cached.load("TST")
    cached.load("TST")
    assert inner.calls == 1
    now[0] = 11
    cached.load("TST")
    assert inner.calls == 2


def test_series_rejects_bad_data():
    dates = pd.bdate_range("2024-01-01", periods=2)
    for bad_dates, bad_values in (
        (dates, [1.0]),
        (dates[:0], []),
        (dates[::-1], [1.0, 2.0]),
        (dates, [1.0, np.nan]),
    ):
        with pytest.raises(ValueError):
            PriceSeries("X", bad_dates, np.array(bad_values), "t")


def test_future_dates_follow_trading_calendar(series):
    friday = PriceSeries("X", pd.DatetimeIndex(["2024-01-05"]), np.array([1.0]), "t")
    assert friday.future_dates(1)[0] == pd.Timestamp("2024-01-08")
    crypto = PriceSeries("X", pd.date_range("2024-01-01", periods=7), np.ones(7), "t")
    assert crypto.future_dates(1)[0] == pd.Timestamp("2024-01-08")
    assert crypto.tail(1).future_dates(1)[0] == pd.Timestamp("2024-01-08")


def test_settings_from_environment():
    settings = Settings.from_env(
        {"FTS_PROVIDERS": "csv, alphavantage", "FTS_ALPHAVANTAGE_KEY": "SECRET"}
    )
    assert settings.providers == ("csv", "alphavantage")
    assert "SECRET" not in repr(settings)
    build_provider(settings)
    with pytest.raises(ValueError):
        build_provider(Settings(providers=("unknown",)))
