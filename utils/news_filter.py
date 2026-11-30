"""
Live High-Impact Economic News Shield (ForexFactory / Faireconomy Public JSON)
==============================================================================
Automatically fetches this week's official economic calendar (zero API key),
caches it locally on disk (refresh every 4 hours to respect rate limits),
and pauses NEW Forex entries on affected currencies around High-Impact
(Red-Folder) world events (e.g., NFP, CPI, FOMC, ECB/BOJ/BOE/BOC/SNB decisions).

Safety guarantees:
- Only pauses affected currency pairs (e.g. a CAD CPI pauses USDCAD & CADJPY,
  while EURUSD & USDJPY keep trading normally).
- Existing open positions are untouched (hard SL/TP + Break-Even Shield stay live).
- Fails open gracefully if offline or feed unreachable (never crashes the bot;
  live spread guard + daily loss limit continue protecting the account).
- Pure ASCII logging for Windows cp1252 terminal safety.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
TRACKED_CURRENCIES = {"USD", "EUR", "JPY", "GBP", "CAD", "CHF", "AUD", "NZD"}


class EconomicNewsFilter:
    """Fetches, caches, and checks High-Impact Forex economic calendar events."""

    def __init__(
        self,
        config: Optional[dict] = None,
        cache_path: Optional[str] = None,
        custom_logger=None,
    ):
        self.config = config or {}
        self.log = custom_logger or logger
        nf_cfg = self.config.get("news_filter", {})

        self.enabled: bool = bool(nf_cfg.get("enabled", True))
        self.feed_url: str = str(nf_cfg.get("feed_url", DEFAULT_FEED_URL))
        self.before_minutes: int = int(nf_cfg.get("before_minutes", 30))
        self.after_minutes: int = int(nf_cfg.get("after_minutes", 30))
        self.refresh_hours: float = float(nf_cfg.get("refresh_hours", 4.0))
        self.block_impacts: Set[str] = {
            str(x).strip().lower() for x in nf_cfg.get("impacts", ["High"])
        }

        if cache_path:
            self.cache_path = cache_path
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.cache_path = os.path.join(base_dir, "news_calendar_cache.json")

        self._events: List[dict] = []
        self._last_fetch_ts: float = 0.0
        self._last_briefing_date: Optional[str] = None
        self._notified_events: Set[str] = set()

        self._load_cache_from_disk()

    # ------------------------------------------------------------------
    # Parsing & Caching
    # ------------------------------------------------------------------
    @staticmethod
    def parse_event_time_utc(date_str: str) -> Optional[datetime]:
        if not date_str:
            return None
        try:
            dt = datetime.fromisoformat(str(date_str).strip())
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None

    @staticmethod
    def extract_currencies(symbol: str) -> Tuple[str, ...]:
        s = "".join(ch for ch in str(symbol).upper() if ch.isalpha())
        if len(s) >= 6:
            c1, c2 = s[:3], s[3:6]
            if c1 in TRACKED_CURRENCIES or c2 in TRACKED_CURRENCIES:
                return (c1, c2)
        return ()

    def _load_cache_from_disk(self) -> None:
        if not os.path.exists(self.cache_path):
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self._last_fetch_ts = float(payload.get("fetched_at", 0.0))
            raw_events = payload.get("events", [])
            if isinstance(raw_events, list):
                self._events = self._normalize_events(raw_events)
        except Exception as e:
            self.log.debug(f"[NEWS] Could not read cache: {e}")

    def _save_cache_to_disk(self, raw_events: List[dict]) -> None:
        try:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"fetched_at": self._last_fetch_ts, "events": raw_events},
                    f,
                    indent=2,
                )
        except Exception as e:
            self.log.debug(f"[NEWS] Could not write cache: {e}")

    def _normalize_events(self, raw_events: List[dict]) -> List[dict]:
        parsed: List[dict] = []
        for ev in raw_events:
            if not isinstance(ev, dict):
                continue
            impact = str(ev.get("impact", "")).strip()
            if impact.lower() not in self.block_impacts:
                continue
            dt_utc = self.parse_event_time_utc(ev.get("date", ""))
            if dt_utc is None:
                continue
            ccy = str(ev.get("country", "")).strip().upper()
            title = str(ev.get("title", "Economic Event")).strip()
            # ASCII sanitize for safe Windows cp1252 logs
            title_ascii = title.encode("ascii", errors="ignore").decode("ascii").strip() or "Economic Event"
            parsed.append(
                {
                    "country": ccy,
                    "title": title_ascii,
                    "impact": impact,
                    "dt_utc": dt_utc,
                    "date_raw": str(ev.get("date", "")),
                    "forecast": str(ev.get("forecast", "") or ""),
                    "previous": str(ev.get("previous", "") or ""),
                    "uid": f"{ccy}|{title_ascii}|{dt_utc.isoformat()}",
                }
            )
        parsed.sort(key=lambda x: x["dt_utc"])
        return parsed

    def set_events_for_test(self, raw_events: List[dict]) -> None:
        """Inject synthetic events for deterministic unit tests (no network)."""
        self._events = self._normalize_events(raw_events)
        self._last_fetch_ts = time.time()

    def refresh_if_needed(self, force: bool = False) -> bool:
        if not self.enabled:
            return False
        now_ts = time.time()
        age_hours = (now_ts - self._last_fetch_ts) / 3600.0
        if (not force) and self._last_fetch_ts > 0 and age_hours < self.refresh_hours:
            return True

        try:
            req = urllib.request.Request(
                self.feed_url,
                headers={"User-Agent": "Mozilla/5.0 (ForexBot NewsShield)"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw_data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if isinstance(raw_data, list):
                self._last_fetch_ts = now_ts
                self._events = self._normalize_events(raw_data)
                self._save_cache_to_disk(raw_data)
                self.log.info(
                    f"[NEWS SHIELD] Refreshed economic calendar: "
                    f"{len(self._events)} High-Impact events loaded for this week."
                )
                return True
        except Exception as e:
            # Back off 15 minutes before retrying so we don't spam errors every cycle
            self._last_fetch_ts = now_ts - max(0.0, (self.refresh_hours * 3600.0) - 900.0)
            self.log.warning(
                f"[NEWS SHIELD] Calendar refresh failed ({e}). "
                f"Using cached events ({len(self._events)} loaded) + Spread Guard."
            )
        return False

    # ------------------------------------------------------------------
    # Trade Gating & Daily Briefing
    # ------------------------------------------------------------------
    def check_blackout(
        self,
        symbol: str,
        now_utc: Optional[datetime] = None,
    ) -> Tuple[bool, str, Optional[dict]]:
        """
        Check if `symbol` is currently inside a High-Impact news blackout window.
        Returns (is_blocked, human_reason, matched_event_or_None).
        """
        if not self.enabled:
            return False, "", None

        ccys = set(self.extract_currencies(symbol))
        if not ccys:
            return False, "", None

        if now_utc is None:
            self.refresh_if_needed()
            now_utc = datetime.now(timezone.utc)
        elif now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)

        before_delta = timedelta(minutes=self.before_minutes)
        after_delta = timedelta(minutes=self.after_minutes)

        for ev in self._events:
            ev_ccy = ev["country"]
            if ev_ccy != "ALL" and ev_ccy not in ccys:
                continue
            ev_dt = ev["dt_utc"]
            if (ev_dt - before_delta) <= now_utc <= (ev_dt + after_delta):
                mins_diff = int(round((ev_dt - now_utc).total_seconds() / 60.0))
                if mins_diff > 0:
                    timing = f"in {mins_diff}m"
                elif mins_diff < 0:
                    timing = f"{abs(mins_diff)}m ago"
                else:
                    timing = "NOW"
                reason = (
                    f"NEWS SHIELD: High-Impact {ev_ccy} '{ev['title']}' ({timing}) - "
                    f"pausing new {symbol} entries (+/-{self.before_minutes}m/{self.after_minutes}m)"
                )
                return True, reason, ev

        return False, "", None

    def should_notify_event(self, ev: dict) -> bool:
        uid = ev.get("uid", "")
        if not uid or uid in self._notified_events:
            return False
        self._notified_events.add(uid)
        return True

    def get_today_briefing(
        self,
        symbols: Optional[List[str]] = None,
        now_utc: Optional[datetime] = None,
        once_per_day: bool = True,
    ) -> Optional[str]:
        """
        Build a concise ASCII briefing of today's High-Impact events affecting
        our tracked Forex currencies. Returns None if already sent today or none.
        """
        if not self.enabled:
            return None
        if now_utc is None:
            self.refresh_if_needed()
            now_utc = datetime.now(timezone.utc)
        elif now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)

        day_key = now_utc.strftime("%Y-%m-%d")
        if once_per_day and self._last_briefing_date == day_key:
            return None

        relevant_ccys: Set[str] = set()
        if symbols:
            for s in symbols:
                relevant_ccys.update(self.extract_currencies(s))
        if not relevant_ccys:
            relevant_ccys = {"USD", "EUR", "JPY", "GBP", "CAD", "CHF"}

        today_events = [
            ev for ev in self._events
            if ev["dt_utc"].strftime("%Y-%m-%d") == day_key
            and (ev["country"] == "ALL" or ev["country"] in relevant_ccys)
        ]

        if once_per_day:
            self._last_briefing_date = day_key

        if not today_events:
            return None

        lines = [f"Today's High-Impact Forex News ({day_key} UTC) - Auto-Shield +/-{self.before_minutes}m:"]
        for ev in today_events:
            t_utc = ev["dt_utc"].strftime("%H:%M UTC")
            fc = f" (Fcst: {ev['forecast']})" if ev.get("forecast") else ""
            lines.append(f"- {t_utc} | {ev['country']} | {ev['title']}{fc}")
        return "\n".join(lines)
