"""Background confirmation checks for the measurable RPG playbook rule."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, time, timezone
from math import isfinite
from typing import Any, Callable, Dict, Optional, Set
from zoneinfo import ZoneInfo

from data_provider.alpaca_market_data import (
    AlpacaMarketDataClient,
    AlpacaMarketDataError,
)
from src.core.trading_calendar import (
    MarketPhase,
    get_market_for_stock,
    get_market_now,
    infer_market_phase,
)
from src.report_language import normalize_report_language

logger = logging.getLogger(__name__)

_NEW_YORK = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class RPGConfirmation:
    """A completed hourly close below the opening 30-minute candle low."""

    session_date: str
    opening_low: float
    hourly_close: float
    hourly_end_et: str


def _parse_et_timestamp(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(_NEW_YORK)


def _finite_price(value: Any) -> Optional[float]:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if isfinite(price) else None


def evaluate_rpg_confirmation(
    bars: list[Dict[str, Any]],
    session_date: str,
) -> Optional[RPGConfirmation]:
    """Return a confirmation only when both required candles are complete."""
    opening_bar = None
    opening_start = None
    opening_end = None
    for bar in bars:
        if bar.get("timeframe") != "30m":
            continue
        start = _parse_et_timestamp(bar.get("start_et"))
        end = _parse_et_timestamp(bar.get("end_et"))
        if start is not None and start.time().replace(tzinfo=None) == time(9, 30):
            opening_bar = bar
            opening_start = start
            opening_end = end
            break

    if (
        opening_bar is None
        or opening_start is None
        or opening_end is None
        or opening_bar.get("is_complete") is not True
        or opening_bar.get("has_missing_minutes") is not False
    ):
        return None

    opening = _finite_price(opening_bar.get("open"))
    opening_close = _finite_price(opening_bar.get("close"))
    opening_low = _finite_price(opening_bar.get("low"))
    if (
        opening is None
        or opening_close is None
        or opening_low is None
        or opening_close <= opening
    ):
        return None

    completed_hours = []
    for bar in bars:
        if bar.get("timeframe") != "1h":
            continue
        start = _parse_et_timestamp(bar.get("start_et"))
        if (
            start is not None
            and start >= opening_end
            and bar.get("is_complete") is True
            and bar.get("has_missing_minutes") is False
        ):
            completed_hours.append((start, bar))

    for _, bar in sorted(completed_hours, key=lambda item: item[0]):
        close = _finite_price(bar.get("close"))
        end = _parse_et_timestamp(bar.get("end_et"))
        if close is not None and end is not None and close < opening_low:
            return RPGConfirmation(
                session_date=session_date,
                opening_low=opening_low,
                hourly_close=close,
                hourly_end_et=end.strftime("%Y-%m-%d %H:%M ET"),
            )
    return None


class DayTradingPlaybookMonitor:
    """Poll US watchlist symbols and notify only on a confirmed RPG setup."""

    def __init__(
        self,
        *,
        config_provider: Optional[Callable[[], Any]] = None,
        notifier: Optional[Any] = None,
        client_factory: Callable[[], Any] = AlpacaMarketDataClient.from_env,
        now_provider: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.config_provider = config_provider or self._default_config_provider
        self.notifier = notifier
        self.client_factory = client_factory
        self.now_provider = now_provider
        self._notified_sessions: Set[str] = set()

    @staticmethod
    def _default_config_provider() -> Any:
        from src.config import get_config

        return get_config()

    @staticmethod
    def _is_market_window(now: datetime) -> bool:
        phase = infer_market_phase("us", current_time=now)
        if phase in {MarketPhase.INTRADAY, MarketPhase.CLOSING_AUCTION}:
            return True
        if phase != MarketPhase.POSTMARKET:
            return False
        local_now = get_market_now("us", current_time=now)
        return (local_now.hour, local_now.minute) <= (16, 5)

    def run_once(self) -> Dict[str, int]:
        """Check today's completed candles, containing failures per symbol."""
        stats = {"scanned": 0, "confirmed": 0, "notified": 0, "failed": 0}
        try:
            config = self.config_provider()
        except Exception as exc:
            stats["failed"] += 1
            logger.warning("[DayTradingPlaybook] Failed to load runtime config: %s", exc)
            return stats

        if not getattr(config, "agent_day_trading_playbook_monitor_enabled", False):
            return stats

        now = self.now_provider()
        if not self._is_market_window(now):
            return stats

        local_now = get_market_now("us", current_time=now)
        session_date = local_now.date().isoformat()
        raw_symbols = getattr(config, "stock_list", None) or []
        if isinstance(raw_symbols, str):
            raw_symbols = raw_symbols.split(",")
        symbols = list(
            dict.fromkeys(
                str(symbol).strip().upper()
                for symbol in raw_symbols
                if get_market_for_stock(str(symbol).strip()) == "us"
            )
        )
        if not symbols:
            return stats

        try:
            client = self.client_factory()
        except AlpacaMarketDataError as exc:
            stats["failed"] += len(symbols)
            logger.warning("[DayTradingPlaybook] Alpaca data unavailable: %s", exc)
            return stats

        with client:
            for symbol in symbols:
                stats["scanned"] += 1
                try:
                    response = client.get_playbook_bars(
                        symbol,
                        session_date=session_date,
                    )
                except AlpacaMarketDataError as exc:
                    stats["failed"] += 1
                    logger.warning(
                        "[DayTradingPlaybook] Alpaca request failed for %s: %s",
                        symbol,
                        exc,
                    )
                    continue

                if not isinstance(response, dict):
                    stats["failed"] += 1
                    logger.warning(
                        "[DayTradingPlaybook] Invalid response for %s",
                        symbol,
                    )
                    continue
                if response.get("status") != "ok":
                    continue
                bars = response.get("data")
                if not isinstance(bars, list):
                    stats["failed"] += 1
                    logger.warning(
                        "[DayTradingPlaybook] Invalid bar response for %s",
                        symbol,
                    )
                    continue

                confirmation = evaluate_rpg_confirmation(bars, session_date)
                if confirmation is None:
                    continue
                stats["confirmed"] += 1

                dedup_key = f"{session_date}:RPG:{symbol}"
                if dedup_key in self._notified_sessions:
                    continue
                try:
                    result = self._send_confirmation(config, symbol, confirmation, dedup_key)
                except Exception as exc:
                    stats["failed"] += 1
                    logger.exception(
                        "[DayTradingPlaybook] Notification failed for %s: %s",
                        symbol,
                        exc,
                    )
                    continue
                if getattr(result, "success", False):
                    self._notified_sessions.add(dedup_key)
                    stats["notified"] += 1
                else:
                    logger.warning(
                        "[DayTradingPlaybook] Notification was not delivered for %s: %s",
                        symbol,
                        getattr(result, "status", "unknown"),
                    )
        return stats

    def _send_confirmation(
        self,
        config: Any,
        symbol: str,
        confirmation: RPGConfirmation,
        dedup_key: str,
    ) -> Any:
        from src.notification import NotificationBuilder, NotificationService

        notifier = self.notifier if self.notifier is not None else NotificationService()
        language = normalize_report_language(
            getattr(config, "report_language", "zh")
        )
        if language == "en":
            title = f"RPG rule matched | {symbol}"
            message = (
                f"Session: {confirmation.session_date} (ET)\n"
                f"- Opening 9:30-10:00 candle closed green; low: "
                f"${confirmation.opening_low:.2f}.\n"
                f"- Completed hourly candle closed below that low; close: "
                f"${confirmation.hourly_close:.2f} at "
                f"{confirmation.hourly_end_et}.\n"
                "Feed: Alpaca IEX, not consolidated SIP.\n"
                "This is a rulebook match, not a trade order or personalized "
                "financial advice."
            )
        elif language == "ko":
            title = f"RPG 규칙 충족 | {symbol}"
            message = (
                f"세션: {confirmation.session_date} (ET)\n"
                f"- 9:30-10:00 첫 캔들이 양봉으로 마감; 저가: "
                f"${confirmation.opening_low:.2f}.\n"
                f"- 완료된 시간봉이 해당 저가 아래에서 마감; 종가: "
                f"${confirmation.hourly_close:.2f}, "
                f"{confirmation.hourly_end_et}.\n"
                "데이터: Alpaca IEX (통합 SIP 데이터 아님).\n"
                "규칙 일치 알림이며 주문이나 개인 맞춤형 투자 조언이 아닙니다."
            )
        else:
            title = f"RPG 规则确认 | {symbol}"
            message = (
                f"交易日：{confirmation.session_date} (ET)\n"
                f"- 9:30-10:00 首根 K 线收阳；低点："
                f"${confirmation.opening_low:.2f}。\n"
                f"- 已完成的小时 K 线收盘低于该低点；收盘价："
                f"${confirmation.hourly_close:.2f}，时间："
                f"{confirmation.hourly_end_et}。\n"
                "数据源：Alpaca IEX，非 SIP 综合行情。\n"
                "这只是规则匹配提醒，不是下单指令或个性化投资建议。"
            )

        return notifier.send_with_results(
            NotificationBuilder.build_simple_alert(
                title,
                message,
                alert_type="warning",
            ),
            route_type="alert",
            severity="warning",
            dedup_key=f"day-trading-playbook:{dedup_key}",
        )
