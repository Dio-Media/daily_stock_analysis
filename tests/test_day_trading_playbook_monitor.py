from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.core.trading_calendar import MarketPhase
from src.services.day_trading_playbook_monitor import (
    DayTradingPlaybookMonitor,
    evaluate_rpg_confirmation,
)


def _bar(
    timeframe: str,
    start_et: str,
    end_et: str,
    *,
    open_price: float = 100.0,
    low: float = 95.0,
    close: float = 94.0,
    complete: bool = True,
    missing: bool = False,
) -> dict:
    return {
        "timeframe": timeframe,
        "start_et": start_et,
        "end_et": end_et,
        "open": open_price,
        "low": low,
        "close": close,
        "is_complete": complete,
        "has_missing_minutes": missing,
    }


def _confirmed_bars() -> list[dict]:
    return [
        _bar(
            "30m",
            "2026-06-05T09:30:00-04:00",
            "2026-06-05T10:00:00-04:00",
            open_price=100.0,
            low=95.0,
            close=102.0,
        ),
        _bar(
            "1h",
            "2026-06-05T10:00:00-04:00",
            "2026-06-05T11:00:00-04:00",
            open_price=102.0,
            low=93.0,
            close=94.0,
        ),
    ]


def test_evaluate_rpg_requires_completed_green_opening_candle_and_hourly_close() -> None:
    confirmation = evaluate_rpg_confirmation(_confirmed_bars(), "2026-06-05")

    assert confirmation is not None
    assert confirmation.opening_low == 95.0
    assert confirmation.hourly_close == 94.0
    assert confirmation.hourly_end_et == "2026-06-05 11:00 ET"


def test_evaluate_rpg_rejects_incomplete_or_non_confirming_candles() -> None:
    bars = _confirmed_bars()
    bars[0]["is_complete"] = False
    assert evaluate_rpg_confirmation(bars, "2026-06-05") is None

    bars = _confirmed_bars()
    bars[0]["has_missing_minutes"] = True
    assert evaluate_rpg_confirmation(bars, "2026-06-05") is None

    bars = _confirmed_bars()
    bars[0]["close"] = bars[0]["open"]
    assert evaluate_rpg_confirmation(bars, "2026-06-05") is None

    bars = _confirmed_bars()
    bars[1]["close"] = bars[0]["low"]
    assert evaluate_rpg_confirmation(bars, "2026-06-05") is None

    bars = _confirmed_bars()
    bars[1]["has_missing_minutes"] = True
    assert evaluate_rpg_confirmation(bars, "2026-06-05") is None


def test_monitor_scans_only_us_watchlist_and_deduplicates_successful_alerts() -> None:
    config = SimpleNamespace(
        agent_day_trading_playbook_monitor_enabled=True,
        stock_list=["SPY", "600519", "AAPL", "SPY"],
        report_language="en",
    )
    client = MagicMock()
    client.__enter__.return_value = client
    client.get_playbook_bars.return_value = {
        "status": "ok",
        "data": _confirmed_bars(),
    }
    notifier = MagicMock()
    notifier.send_with_results.return_value = SimpleNamespace(
        success=True,
        status="sent",
    )
    monitor = DayTradingPlaybookMonitor(
        config_provider=lambda: config,
        notifier=notifier,
        client_factory=lambda: client,
        now_provider=lambda: datetime(2026, 6, 5, 15, 0, tzinfo=timezone.utc),
    )

    with patch(
        "src.services.day_trading_playbook_monitor.infer_market_phase",
        return_value=MarketPhase.INTRADAY,
    ):
        first = monitor.run_once()
        second = monitor.run_once()

    assert first["scanned"] == 2
    assert first["notified"] == 2
    assert second["confirmed"] == 2
    assert second["notified"] == 0
    assert client.get_playbook_bars.call_count == 4
    assert notifier.send_with_results.call_count == 2
    assert notifier.send_with_results.call_args.kwargs["route_type"] == "alert"
    assert notifier.send_with_results.call_args.kwargs["severity"] == "warning"


def test_monitor_fails_closed_outside_us_market_session() -> None:
    config = SimpleNamespace(
        agent_day_trading_playbook_monitor_enabled=True,
        stock_list=["SPY"],
        report_language="en",
    )
    client_factory = MagicMock()
    monitor = DayTradingPlaybookMonitor(
        config_provider=lambda: config,
        client_factory=client_factory,
        now_provider=lambda: datetime(2026, 6, 5, 22, 0, tzinfo=timezone.utc),
    )

    with patch(
        "src.services.day_trading_playbook_monitor.infer_market_phase",
        return_value=MarketPhase.UNKNOWN,
    ):
        stats = monitor.run_once()

    assert stats["scanned"] == 0
    client_factory.assert_not_called()
