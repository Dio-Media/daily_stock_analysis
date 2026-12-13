from __future__ import annotations

import httpx
import pytest

from data_provider.alpaca_market_data import (
    AlpacaMarketDataClient,
    AlpacaMarketDataError,
)


def _mock_transport(payload: dict, *, status_code: int = 200):
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code, json=payload)

    return httpx.MockTransport(respond), requests


def test_intraday_bars_are_aggregated_and_keep_iex_completeness_metadata() -> None:
    payload = {
        "bars": [
            {"t": "2025-03-10T13:30:00Z", "o": 100, "h": 101, "l": 99, "c": 100.5, "v": 10},
            {"t": "2025-03-10T13:59:00Z", "o": 100.5, "h": 102, "l": 100, "c": 101.5, "v": 20},
            {"t": "2025-03-10T14:00:00Z", "o": 101.5, "h": 103, "l": 101, "c": 102, "v": 30},
            {"t": "2025-03-10T14:59:00Z", "o": 102, "h": 104, "l": 101.5, "c": 103, "v": 40},
        ]
    }
    transport, requests = _mock_transport(payload)

    with AlpacaMarketDataClient("test-key", "test-secret", transport=transport) as client:
        result = client.get_playbook_bars("spy", session_date="2025-03-10")

    assert result["status"] == "ok"
    assert result["feed"] == "iex"
    assert len(result["data"]) == 2
    first, second = result["data"]
    assert (first["timeframe"], first["open"], first["high"], first["low"], first["close"]) == (
        "30m",
        100.0,
        102.0,
        99.0,
        101.5,
    )
    assert first["volume"] == 30
    assert first["observed_minutes"] == 2
    assert first["has_missing_minutes"] is True
    assert first["is_complete"] is False
    assert second["timeframe"] == "1h"
    assert second["volume"] == 70
    assert requests[0].url.path == "/v2/stocks/SPY/bars"
    assert requests[0].url.params["timeframe"] == "1Min"
    assert requests[0].url.params["feed"] == "iex"
    assert requests[0].headers["APCA-API-KEY-ID"] == "test-key"


def test_options_chain_filters_and_parses_contract_snapshot() -> None:
    payload = {
        "snapshots": {
            "AAPL250321C00200000": {
                "latestQuote": {
                    "bp": 3.1,
                    "ap": 3.4,
                    "bs": 10,
                    "as": 12,
                    "t": "2099-03-20T14:00:00Z",
                },
                "latestTrade": {"p": 3.25, "t": "2025-03-20T14:00:01Z"},
                "dailyBar": {"v": 42},
                "impliedVolatility": 0.31,
                "greeks": {"delta": 0.52, "gamma": 0.03},
            }
        },
        "next_page_token": "more",
    }
    transport, requests = _mock_transport(payload)

    with AlpacaMarketDataClient("test-key", "test-secret", transport=transport) as client:
        result = client.get_options_chain(
            "AAPL",
            option_type="CALL",
            expiration_date="2025-03-21",
            strike_price_gte=200,
            strike_price_lte=200,
            limit=10,
        )

    contract = result["data"][0]
    assert result["feed"] == "indicative"
    assert result["count"] == 1
    assert contract["metadata_status"] == "parsed"
    assert contract["expiration_date"] == "2025-03-21"
    assert contract["option_type"] == "call"
    assert contract["strike"] == 200
    assert contract["bid"] == 3.1
    assert contract["ask"] == 3.4
    assert contract["quote_timestamp_valid"] is True
    assert contract["quote_timestamp_is_future"] is True
    assert contract["quote_age_seconds"] < 0
    assert contract["daily_volume"] == 42
    assert contract["greeks"]["delta"] == 0.52
    assert result["next_page_token"] == "more"
    assert requests[0].url.path == "/v1beta1/options/snapshots/AAPL"
    assert requests[0].url.params["feed"] == "indicative"
    assert requests[0].url.params["type"] == "call"
    assert requests[0].url.params["expiration_date"] == "2025-03-21"


@pytest.mark.parametrize("limit", [0, -1, 1001, "invalid", True, 1.5])
def test_options_chain_rejects_invalid_limit(limit) -> None:
    transport, _ = _mock_transport({"snapshots": {}})
    with AlpacaMarketDataClient("test-key", "test-secret", transport=transport) as client:
        with pytest.raises(AlpacaMarketDataError, match="limit must be an integer"):
            client.get_options_chain("AAPL", limit=limit)


def test_options_chain_rejects_invalid_strike_range() -> None:
    transport, _ = _mock_transport({"snapshots": {}})
    with AlpacaMarketDataClient("test-key", "test-secret", transport=transport) as client:
        with pytest.raises(AlpacaMarketDataError, match="cannot be greater"):
            client.get_options_chain(
                "AAPL",
                strike_price_gte=210,
                strike_price_lte=200,
            )
        with pytest.raises(AlpacaMarketDataError, match="non-negative number"):
            client.get_options_chain("AAPL", strike_price_gte=float("inf"))


def test_provider_error_is_explicit_and_credentials_are_not_in_error() -> None:
    transport, _ = _mock_transport(
        {"message": "subscription does not permit this feed: private-secret"},
        status_code=403,
    )
    with AlpacaMarketDataClient("private-key", "private-secret", transport=transport) as client:
        with pytest.raises(AlpacaMarketDataError) as error:
            client.get_options_chain("AAPL")

    assert "HTTP 403" in str(error.value)
    assert "private-key" not in str(error.value)
    assert "private-secret" not in str(error.value)


def test_options_chain_reports_malformed_snapshot_entries() -> None:
    transport, _ = _mock_transport({"snapshots": {"AAPL250321C00200000": None}})
    with AlpacaMarketDataClient("test-key", "test-secret", transport=transport) as client:
        result = client.get_options_chain("AAPL")

    assert result["status"] == "error"
    assert result["malformed_snapshot_count"] == 1
    assert "malformed options snapshot" in result["error"]


def test_missing_credentials_are_reported(monkeypatch) -> None:
    monkeypatch.setenv("ALPACA_API_KEY_ID", "")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "")
    with pytest.raises(AlpacaMarketDataError, match="Set ALPACA_API_KEY_ID"):
        AlpacaMarketDataClient.from_env()


def test_intraday_tool_returns_missing_credentials_error(monkeypatch) -> None:
    from src.agent.tools.data_tools import _handle_get_intraday_bars

    monkeypatch.setenv("ALPACA_API_KEY_ID", "")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "")
    result = _handle_get_intraday_bars("SPY")

    assert result["status"] == "error"
    assert "ALPACA_API_KEY_ID" in result["error"]


def test_alpaca_tools_are_registered_for_agent_skills() -> None:
    from src.agent.tools.data_tools import ALL_DATA_TOOLS

    names = {tool.name for tool in ALL_DATA_TOOLS}
    assert {"get_intraday_bars", "get_options_chain"} <= names
