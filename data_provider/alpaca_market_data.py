"""Read-only Alpaca market-data access for Agent intraday tools."""

from __future__ import annotations

import os
import re
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from typing import Any, Optional
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx

_BASE_URL = "https://data.alpaca.markets"
_NEW_YORK = ZoneInfo("America/New_York")
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,14}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_OCC_OPTION_RE = re.compile(r"^([A-Z0-9. ]{1,6})(\d{6})([CP])(\d{8})$")
_MAX_CHAIN_LIMIT = 1000


class AlpacaMarketDataError(RuntimeError):
    """Raised when Alpaca market data is unavailable or invalid."""


def _normalize_symbol(symbol: str) -> str:
    normalized = str(symbol or "").strip().upper()
    if not _SYMBOL_RE.fullmatch(normalized):
        raise AlpacaMarketDataError(
            "Expected a US stock or ETF ticker such as SPY, QQQ, AAPL, or AMZN."
        )
    return normalized


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_session_date(value: Optional[str]) -> date:
    if value is None or not str(value).strip():
        return datetime.now(_NEW_YORK).date()
    raw_value = str(value).strip()
    try:
        if not _DATE_RE.fullmatch(raw_value):
            raise ValueError("date must use YYYY-MM-DD format")
        return date.fromisoformat(raw_value)
    except ValueError as exc:
        raise AlpacaMarketDataError("session_date must use YYYY-MM-DD format.") from exc


def _parse_option_symbol(symbol: str) -> dict[str, Any]:
    match = _OCC_OPTION_RE.fullmatch(symbol)
    if match is None:
        return {"metadata_status": "unparsed_contract_symbol"}
    root, expiry, option_type, strike_millis = match.groups()
    year = int(expiry[:2])
    year += 2000 if year < 70 else 1900
    try:
        expiration_date = date(year, int(expiry[2:4]), int(expiry[4:6]))
    except ValueError:
        return {"metadata_status": "unparsed_contract_symbol"}
    return {
        "metadata_status": "parsed",
        "root_symbol": root.strip(),
        "expiration_date": expiration_date.isoformat(),
        "option_type": "call" if option_type == "C" else "put",
        "strike": int(strike_millis) / 1000.0,
    }


def _aggregate_playbook_bars(
    rows: list[dict[str, Any]],
    session_day: date,
    now: datetime,
) -> list[dict[str, Any]]:
    session_open = datetime.combine(session_day, time(9, 30), _NEW_YORK)
    first_hour_start = datetime.combine(session_day, time(10, 0), _NEW_YORK)
    session_close = datetime.combine(session_day, time(16, 0), _NEW_YORK)
    now_et = now.astimezone(_NEW_YORK)
    buckets: dict[datetime, list[tuple[datetime, dict[str, Any]]]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise AlpacaMarketDataError("Alpaca returned a malformed intraday bar.")
        timestamp = _parse_timestamp(row.get("t"))
        if timestamp is None:
            raise AlpacaMarketDataError("Alpaca returned a bar with an invalid timestamp.")
        timestamp_et = timestamp.astimezone(_NEW_YORK).replace(second=0, microsecond=0)
        if timestamp_et < session_open or timestamp_et >= session_close:
            continue
        if timestamp_et < first_hour_start:
            bucket_start = session_open
        else:
            elapsed_hours = int((timestamp_et - first_hour_start).total_seconds() // 3600)
            bucket_start = first_hour_start + timedelta(hours=elapsed_hours)
        buckets.setdefault(bucket_start, []).append((timestamp_et, row))

    result: list[dict[str, Any]] = []
    for bucket_start in sorted(buckets):
        items = sorted(buckets[bucket_start], key=lambda item: item[0])
        bucket_end = min(
            bucket_start + (timedelta(minutes=30) if bucket_start == session_open else timedelta(hours=1)),
            session_close,
        )
        observed_minutes = len({timestamp for timestamp, _ in items})
        expected_minutes = int((bucket_end - bucket_start).total_seconds() // 60)
        values = [row for _, row in items]
        try:
            open_price = float(values[0]["o"])
            high_price = max(float(row["h"]) for row in values)
            low_price = min(float(row["l"]) for row in values)
            close_price = float(values[-1]["c"])
            volume = sum(int(row.get("v", 0) or 0) for row in values)
        except (KeyError, TypeError, ValueError) as exc:
            raise AlpacaMarketDataError("Alpaca returned a malformed intraday bar.") from exc

        result.append(
            {
                "timeframe": "30m" if bucket_start == session_open else "1h",
                "start_et": bucket_start.isoformat(),
                "end_et": bucket_end.isoformat(),
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "volume": volume,
                "observed_minutes": observed_minutes,
                "expected_minutes": expected_minutes,
                "has_missing_minutes": observed_minutes < expected_minutes,
                "is_complete": (
                    bucket_end <= now_et and observed_minutes == expected_minutes
                ),
                "latest_source_bar_at": items[-1][0].isoformat(),
            }
        )
    return result


class AlpacaMarketDataClient:
    """Small, read-only client for Alpaca stock bars and options snapshots."""

    def __init__(
        self,
        api_key_id: str,
        api_secret_key: str,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        if not api_key_id.strip() or not api_secret_key.strip():
            raise AlpacaMarketDataError(
                "Set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in .env to enable Alpaca data."
            )
        self._credentials = (api_key_id.strip(), api_secret_key.strip())
        self._client = httpx.Client(
            base_url=_BASE_URL,
            headers={
                "APCA-API-KEY-ID": self._credentials[0],
                "APCA-API-SECRET-KEY": self._credentials[1],
            },
            timeout=httpx.Timeout(12.0, connect=5.0),
            transport=transport,
        )

    @classmethod
    def from_env(cls) -> "AlpacaMarketDataClient":
        return cls(
            os.getenv("ALPACA_API_KEY_ID", ""),
            os.getenv("ALPACA_API_SECRET_KEY", ""),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AlpacaMarketDataClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.get(path, params=params)
        except httpx.TimeoutException as exc:
            raise AlpacaMarketDataError("Alpaca market-data request timed out.") from exc
        except httpx.RequestError as exc:
            raise AlpacaMarketDataError(
                f"Alpaca market-data request failed ({type(exc).__name__})."
            ) from exc

        if response.is_error:
            detail = ""
            try:
                body = response.json()
            except ValueError:
                body = {}
            if isinstance(body, dict):
                detail = str(body.get("message") or body.get("code") or "").strip()
            for credential in self._credentials:
                detail = detail.replace(credential, "[REDACTED]")
            suffix = f": {detail[:240]}" if detail else ""
            raise AlpacaMarketDataError(
                f"Alpaca returned HTTP {response.status_code}{suffix}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise AlpacaMarketDataError("Alpaca returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise AlpacaMarketDataError("Alpaca returned an unexpected response shape.")
        return payload

    def get_playbook_bars(
        self,
        stock_code: str,
        session_date: Optional[str] = None,
    ) -> dict[str, Any]:
        symbol = _normalize_symbol(stock_code)
        session_day = _parse_session_date(session_date)
        now = datetime.now(_NEW_YORK)
        if session_day > now.date():
            raise AlpacaMarketDataError("session_date cannot be in the future.")

        session_start = datetime.combine(session_day, time(9, 30), _NEW_YORK)
        session_end = datetime.combine(session_day, time(16, 0), _NEW_YORK)
        if session_day == now.date():
            session_end = min(session_end, now)
        if session_end <= session_start:
            return {
                "status": "no_data",
                "symbol": symbol,
                "session_date": session_day.isoformat(),
                "feed": "iex",
                "data": [],
                "note": "The regular US session has not started yet.",
            }

        payload = self._get_json(
            f"/v2/stocks/{quote(symbol, safe='')}/bars",
            {
                "timeframe": "1Min",
                "start": session_start.isoformat(),
                "end": session_end.isoformat(),
                "feed": "iex",
                "adjustment": "raw",
                "sort": "asc",
                "limit": 10000,
            },
        )
        rows = payload.get("bars")
        if not isinstance(rows, list):
            raise AlpacaMarketDataError("Alpaca response did not contain a bars list.")
        bars = _aggregate_playbook_bars(rows, session_day, now)
        return {
            "status": "ok" if bars else "no_data",
            "symbol": symbol,
            "session_date": session_day.isoformat(),
            "exchange_timezone": "America/New_York",
            "feed": "iex",
            "feed_scope": "IEX only; not consolidated SIP.",
            "aggregation": "9:30-10:00 ET, then 10:00-11:00 ET hourly windows.",
            "data": bars,
            "next_page_token": payload.get("next_page_token"),
            "warnings": (
                ["Bars with missing minute intervals are marked incomplete."]
                if any(bar["has_missing_minutes"] for bar in bars)
                else []
            ),
        }

    def get_options_chain(
        self,
        stock_code: str,
        *,
        option_type: Optional[str] = None,
        expiration_date: Optional[str] = None,
        strike_price_gte: Optional[float] = None,
        strike_price_lte: Optional[float] = None,
        limit: int = 100,
        page_token: Optional[str] = None,
    ) -> dict[str, Any]:
        symbol = _normalize_symbol(stock_code)
        normalized_option_type = str(option_type or "").strip().lower() or None
        if normalized_option_type and normalized_option_type not in {"call", "put"}:
            raise AlpacaMarketDataError("option_type must be 'call' or 'put'.")
        normalized_expiration = str(expiration_date or "").strip() or None
        if normalized_expiration:
            try:
                if not _DATE_RE.fullmatch(normalized_expiration):
                    raise ValueError("date must use YYYY-MM-DD format")
                date.fromisoformat(normalized_expiration)
            except ValueError as exc:
                raise AlpacaMarketDataError(
                    "expiration_date must use YYYY-MM-DD format."
                ) from exc
        normalized_strikes: dict[str, Optional[float]] = {}
        for field, value in (
            ("strike_price_gte", strike_price_gte),
            ("strike_price_lte", strike_price_lte),
        ):
            if value is None:
                normalized_strikes[field] = None
                continue
            if isinstance(value, bool):
                raise AlpacaMarketDataError(f"{field} must be a non-negative number.")
            try:
                strike = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise AlpacaMarketDataError(f"{field} must be a non-negative number.") from exc
            if not isfinite(strike) or strike < 0:
                raise AlpacaMarketDataError(f"{field} must be a non-negative number.")
            normalized_strikes[field] = strike
        minimum_strike = normalized_strikes["strike_price_gte"]
        maximum_strike = normalized_strikes["strike_price_lte"]
        if minimum_strike is not None and maximum_strike is not None and minimum_strike > maximum_strike:
            raise AlpacaMarketDataError(
                "strike_price_gte cannot be greater than strike_price_lte."
            )
        try:
            normalized_limit = int(limit)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AlpacaMarketDataError(
                f"limit must be an integer from 1 to {_MAX_CHAIN_LIMIT}."
            ) from exc
        if (
            isinstance(limit, bool)
            or normalized_limit != limit
            or not 1 <= normalized_limit <= _MAX_CHAIN_LIMIT
        ):
            raise AlpacaMarketDataError(
                f"limit must be an integer from 1 to {_MAX_CHAIN_LIMIT}."
            )

        params: dict[str, Any] = {
            "feed": "indicative",
            "limit": normalized_limit,
        }
        if normalized_option_type:
            params["type"] = normalized_option_type
        if normalized_expiration:
            params["expiration_date"] = normalized_expiration
        if minimum_strike is not None:
            params["strike_price_gte"] = minimum_strike
        if maximum_strike is not None:
            params["strike_price_lte"] = maximum_strike
        if page_token:
            params["page_token"] = page_token

        payload = self._get_json(
            f"/v1beta1/options/snapshots/{quote(symbol, safe='')}",
            params,
        )
        snapshots = payload.get("snapshots")
        if not isinstance(snapshots, dict):
            raise AlpacaMarketDataError(
                "Alpaca response did not contain an options snapshots map."
            )

        now = datetime.now(timezone.utc)
        contracts = []
        malformed_snapshot_count = 0
        for contract_symbol, snapshot in snapshots.items():
            if not isinstance(contract_symbol, str) or not isinstance(snapshot, dict):
                malformed_snapshot_count += 1
                continue
            metadata = _parse_option_symbol(contract_symbol)
            quote_data = snapshot.get("latestQuote")
            trade_data = snapshot.get("latestTrade")
            daily_bar = snapshot.get("dailyBar")
            quote_data = quote_data if isinstance(quote_data, dict) else {}
            trade_data = trade_data if isinstance(trade_data, dict) else {}
            daily_bar = daily_bar if isinstance(daily_bar, dict) else {}
            quote_time = _parse_timestamp(quote_data.get("t"))
            quote_age_seconds = (
                int((now - quote_time).total_seconds())
                if quote_time is not None
                else None
            )
            contracts.append(
                {
                    "contract_symbol": contract_symbol,
                    **metadata,
                    "bid": quote_data.get("bp"),
                    "ask": quote_data.get("ap"),
                    "bid_size": quote_data.get("bs"),
                    "ask_size": quote_data.get("as"),
                    "quote_timestamp": quote_data.get("t"),
                    "quote_timestamp_valid": quote_time is not None,
                    "quote_age_seconds": quote_age_seconds,
                    "quote_timestamp_is_future": (
                        quote_age_seconds is not None and quote_age_seconds < 0
                    ),
                    "last_trade_price": trade_data.get("p"),
                    "last_trade_timestamp": trade_data.get("t"),
                    "daily_volume": daily_bar.get("v"),
                    "implied_volatility": snapshot.get("impliedVolatility"),
                    "greeks": snapshot.get("greeks"),
                }
            )

        if malformed_snapshot_count:
            status = "partial" if contracts else "error"
        else:
            status = "ok" if contracts else "no_data"
        result = {
            "status": status,
            "underlying_symbol": symbol,
            "feed": "indicative",
            "feed_quality": "indicative; not OPRA consolidated options quotes.",
            "count": len(contracts),
            "data": contracts,
            "next_page_token": payload.get("next_page_token"),
            "malformed_snapshot_count": malformed_snapshot_count,
            "warning": (
                "Alpaca Basic indicative options quotes may be delayed or modified; "
                "do not treat them as OPRA real-time executable quotes."
            ),
        }
        if malformed_snapshot_count:
            result["error"] = (
                f"Skipped {malformed_snapshot_count} malformed options snapshot entries."
            )
        return result
