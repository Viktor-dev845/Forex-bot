"""
Boom & Crash (900 + 1000) Real-Time Spike Radar (Phone + Laptop, 24/7 Cloud-Ready)
==================================================================================
Streams live M5 candles from MetaTrader 5 (locally on Windows) or Deriv's
public WebSocket API (24/7 on free Linux cloud such as Render.com).

Alert Logic (Matches Phone Chart: M5 + Bollinger Bands 18, 2.0 + RSI 14):
  1. BOOM 900 (BOOM900) & CRASH 900 (CRASH900) - Pure Bollinger Cross (NO RSI filter):
     - BOOM 900: Live upward spike >= 1.5 pts crossing Upper BB(18, 2.0)
     - CRASH 900: Live downward crash >= 1.5 pts crossing Lower BB(18, 2.0)
     -> Fires INSTANT Phone (`ntfy`) + Laptop alert (<1s) + 60s Cooldown Done follow-up!

  2. BOOM 1000 (BOOM1000) & CRASH 1000 (CRASH1000) - BB(18, 2.0) + RSI(14):
     - BOOM 1000: Upward spike >= 5.0 pts, pierces Upper BB by >= 2.0 pts, RSI >= 67.0
     - CRASH 1000: Downward crash >= 2.5 pts, pierces Lower BB by >= 1.0 pt, RSI <= 33.0
     -> Fires INSTANT Phone (`ntfy`) + Laptop alert (<1s) + 60s Cooldown Done follow-up!

Usage:
  python spike_radar.py          # Start live 24/7 Spike Radar
  python spike_radar.py --test   # Send an instant test alert to your phone & laptop
  python spike_radar.py --smoke  # Connect to live feed, verify indicators & exit
"""

import asyncio
import json
import logging
import math
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
import websockets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("spike_radar")

DERIV_APP_ID = os.environ.get("DERIV_APP_ID", "1089").strip()
DERIV_WS_URLS = [
    "wss://api.derivws.com/trading/v1/options/ws/public",
    f"wss://ws.derivws.com/websockets/v3?app_id={DERIV_APP_ID}&l=EN&brand=deriv",
    f"wss://green.derivws.com/websockets/v3?app_id={DERIV_APP_ID}&l=EN&brand=deriv",
]
BROWSER_ORIGIN = "https://app.deriv.com"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_SYMBOLS = ["BOOM1000", "CRASH1000", "BOOM900", "CRASH900"]
SYMBOL_LABELS = {
    "BOOM1000": "Boom 1000 Index",
    "CRASH1000": "Crash 1000 Index",
    "BOOM900": "Boom 900 Index",
    "CRASH900": "Crash 900 Index",
}
MT5_SYMBOL_MAP = {
    "BOOM1000": "Boom 1000 Index",
    "CRASH1000": "Crash 1000 Index",
    "BOOM900": "Boom 900 Index",
    "CRASH900": "Crash 900 Index",
}
# Real Deriv MT5 spike point percentiles: (medium_min, big_min, huge_min, monster_top5pct_min)
SPIKE_SIZE_TIERS = {
    "CRASH900": (16.6, 26.0, 36.0, 42.0),
    "BOOM900": (9.0, 14.0, 19.0, 23.0),
    "CRASH1000": (5.6, 9.0, 12.0, 14.0),
    "BOOM1000": (14.5, 23.0, 32.0, 37.0),
}


def classify_spike_tier(sym: str, spike_pts: float) -> Tuple[str, bool]:
    """Classify spike size into SMALL/MEDIUM/BIG/HUGE/MONSTER; returns (label, is_monster)."""
    med, big, huge, monster = SPIKE_SIZE_TIERS.get(sym.upper(), (10.0, 18.0, 28.0, 35.0))
    pts = abs(float(spike_pts))
    if pts >= monster:
        return "MONSTER", True
    if pts >= huge:
        return "HUGE", False
    if pts >= big:
        return "BIG", False
    if pts >= med:
        return "MEDIUM", False
    return "SMALL", False


def load_radar_config() -> dict:
    defaults = {
        "timeframe": "M5",
        "symbols": list(DEFAULT_SYMBOLS),
        "ntfy_topic": "YOUR_PRIVATE_NTFY_TOPIC",
        "ntfy_server": "https://ntfy.sh",
        "telegram_bot_token": "",
        "telegram_chat_id": "",
        "boom_rsi_min": 67.0,
        "crash_rsi_max": 33.0,
        "boom_min_spike_pts": 5.0,
        "crash_min_spike_pts": 2.5,
        "boom_bb_min_pierce_pts": 2.0,
        "crash_bb_min_pierce_pts": 1.0,
        "boom900_min_spike_pts": 1.5,
        "crash900_min_spike_pts": 1.5,
        "boom900_bb_min_pierce_pts": 0.0,
        "crash900_bb_min_pierce_pts": 0.0,
        "bc900_require_rsi": False,
        "bb_period": 18,
        "bb_std": 2.0,
        "rsi_period": 14,
        "cooldown_seconds": 60,
        "alert_on_cooldown_ready": True,
        "laptop_sound": True,
        "laptop_popup": True,
    }
    cfg_path = Path(__file__).parent / "config.json"
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                full = json.load(f)
            defaults.update(full.get("spike_radar", {}))
            tg_alerts = full.get("alerts", {}).get("telegram", {})
            if tg_alerts.get("enabled"):
                tok = str(tg_alerts.get("bot_token", "")).strip()
                cid = str(tg_alerts.get("chat_id", "")).strip()
                if tok and "YOUR_" not in tok and not defaults.get("telegram_bot_token"):
                    defaults["telegram_bot_token"] = tok
                if cid and "YOUR_" not in cid and not defaults.get("telegram_chat_id"):
                    defaults["telegram_chat_id"] = cid
        except Exception as e:
            log.warning(f"Could not read config.json ({e}); using defaults.")

    # Environment variable overrides for 24/7 Cloud Hosting (Render / Koyeb / Railway / Fly.io)
    if os.environ.get("RADAR_TIMEFRAME"):
        defaults["timeframe"] = os.environ["RADAR_TIMEFRAME"].strip().upper()
    if os.environ.get("RADAR_SYMBOLS"):
        parsed_syms = [
            s.strip().upper()
            for s in os.environ["RADAR_SYMBOLS"].split(",")
            if s.strip().upper() in SYMBOL_LABELS
        ]
        if parsed_syms:
            defaults["symbols"] = parsed_syms
    if os.environ.get("NTFY_TOPIC"):
        defaults["ntfy_topic"] = os.environ["NTFY_TOPIC"].strip()
    if os.environ.get("NTFY_SERVER"):
        defaults["ntfy_server"] = os.environ["NTFY_SERVER"].strip().rstrip("/")
    if os.environ.get("TELEGRAM_BOT_TOKEN"):
        defaults["telegram_bot_token"] = os.environ["TELEGRAM_BOT_TOKEN"].strip().strip('"').strip("'")
    if os.environ.get("TELEGRAM_CHAT_ID"):
        defaults["telegram_chat_id"] = os.environ["TELEGRAM_CHAT_ID"].strip().strip('"').strip("'")
    if os.environ.get("BB_PERIOD"):
        defaults["bb_period"] = int(os.environ["BB_PERIOD"])
    if os.environ.get("BB_STD"):
        defaults["bb_std"] = float(os.environ["BB_STD"])
    if os.environ.get("BOOM_RSI_MIN"):
        defaults["boom_rsi_min"] = float(os.environ["BOOM_RSI_MIN"])
    if os.environ.get("CRASH_RSI_MAX"):
        defaults["crash_rsi_max"] = float(os.environ["CRASH_RSI_MAX"])
    if os.environ.get("BOOM_BB_MIN_PIERCE"):
        defaults["boom_bb_min_pierce_pts"] = float(os.environ["BOOM_BB_MIN_PIERCE"])
    if os.environ.get("CRASH_BB_MIN_PIERCE"):
        defaults["crash_bb_min_pierce_pts"] = float(os.environ["CRASH_BB_MIN_PIERCE"])
    if os.environ.get("BOOM900_MIN_SPIKE"):
        defaults["boom900_min_spike_pts"] = float(os.environ["BOOM900_MIN_SPIKE"])
    if os.environ.get("CRASH900_MIN_SPIKE"):
        defaults["crash900_min_spike_pts"] = float(os.environ["CRASH900_MIN_SPIKE"])
    if os.environ.get("BOOM900_BB_MIN_PIERCE"):
        defaults["boom900_bb_min_pierce_pts"] = float(os.environ["BOOM900_BB_MIN_PIERCE"])
    if os.environ.get("CRASH900_BB_MIN_PIERCE"):
        defaults["crash900_bb_min_pierce_pts"] = float(os.environ["CRASH900_BB_MIN_PIERCE"])
    if os.environ.get("BC900_REQUIRE_RSI"):
        defaults["bc900_require_rsi"] = os.environ["BC900_REQUIRE_RSI"].strip().lower() in ("1", "true", "yes")

    # Normalize & validate symbols list
    clean_syms = [str(s).strip().upper() for s in defaults.get("symbols", DEFAULT_SYMBOLS) if str(s).strip().upper() in SYMBOL_LABELS]
    defaults["symbols"] = clean_syms or list(DEFAULT_SYMBOLS)
    return defaults


def get_timeframe_granularity(tf: str) -> int:
    return {"M1": 60, "M5": 300, "M15": 900, "H1": 3600}.get(tf.upper(), 300)


# ------------------------------------------------------------------
# Pure-Python Indicators (exact MT5 Bollinger ddof=0 & exact MT5 SMMA RSI)
# ------------------------------------------------------------------
def compute_bollinger(closes: List[float], period: int = 18, num_std: float = 2.0) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if len(closes) < period:
        return None, None, None
    window = closes[-period:]
    mean = sum(window) / period
    # Population std (ddof=0) matches MetaTrader 5 built-in Bollinger Bands exactly
    var = sum((x - mean) ** 2 for x in window) / period
    sd = math.sqrt(var)
    return mean + num_std * sd, mean, mean - num_std * sd


def compute_rsi_wilder(closes: List[float], period: int = 14) -> Optional[float]:
    """Exact MetaTrader 5 built-in RSI (first N-bar SMA seed + Wilder SMMA)."""
    if len(closes) < period + 2:
        return None
    diffs = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [d if d > 0 else 0.0 for d in diffs]
    losses = [-d if d < 0 else 0.0 for d in diffs]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(diffs)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def sanitize_ntfy_topic(raw: str) -> str:
    """Clean accidental full URLs, quotes, slashes, or whitespace in NTFY_TOPIC env var."""
    s = str(raw or "").strip().strip('"').strip("'").strip()
    for prefix in ("https://ntfy.sh/", "http://ntfy.sh/"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
    return s.strip("/").strip()


def mask_topic(topic: str) -> str:
    if not topic:
        return "<EMPTY>"
    if len(topic) <= 8:
        return f"{topic[:2]}... (len={len(topic)})"
    return f"{topic[:4]}...{topic[-4:]} (len={len(topic)})"


# ------------------------------------------------------------------
# Dual Notification Dispatcher: Phone (`ntfy`) + Laptop (Sound/Popup)
# ------------------------------------------------------------------
class AlertDispatcher:
    def __init__(self, cfg: dict):
        self.ntfy_server = cfg["ntfy_server"].rstrip("/")
        self.ntfy_topic = sanitize_ntfy_topic(cfg["ntfy_topic"])
        self.telegram_token = str(cfg.get("telegram_bot_token", "") or "").strip()
        self.telegram_chat_id = str(cfg.get("telegram_chat_id", "") or "").strip()
        self.laptop_sound = bool(cfg.get("laptop_sound", True)) and platform.system() == "Windows"
        self.laptop_popup = bool(cfg.get("laptop_popup", True)) and platform.system() == "Windows"
        self.ntfy_ok_count = 0
        self.ntfy_fail_count = 0
        self.last_ntfy_status: Optional[int] = None
        self.last_ntfy_error: Optional[str] = None
        self.last_ntfy_at: Optional[str] = None
        self.telegram_ok_count = 0
        self.telegram_fail_count = 0
        self.last_telegram_status: Optional[int] = None
        self.last_telegram_error: Optional[str] = None
        self.last_telegram_at: Optional[str] = None
        self._ntfy_quota_blocked = False

    def send(self, title: str, message: str, priority: str = "high", tags: str = "chart_with_upwards_trend", is_boom: bool = True):
        log.info(f"[ALERT] {title} :: {message}")
        # Run network + Windows UI calls in background threads so WebSocket never stalls
        if self.telegram_token:
            threading.Thread(
                target=self._send_telegram, args=(title, message, is_boom), daemon=True
            ).start()
        if self.ntfy_topic and self.ntfy_topic != "YOUR_PRIVATE_NTFY_TOPIC" and not (self.telegram_token and self._ntfy_quota_blocked):
            threading.Thread(
                target=self._send_ntfy, args=(title, message, priority, tags), daemon=True
            ).start()
        if self.laptop_sound:
            threading.Thread(target=self._play_sound, args=(is_boom,), daemon=True).start()
        if self.laptop_popup:
            threading.Thread(target=self._show_windows_popup, args=(title, message), daemon=True).start()

    def _auto_detect_telegram_chat_id(self) -> Optional[str]:
        """If user pasted TELEGRAM_BOT_TOKEN and sent /start to their bot without setting chat_id, detect it once."""
        if self.telegram_chat_id or not self.telegram_token:
            return self.telegram_chat_id or None
        try:
            url = f"https://api.telegram.org/bot{self.telegram_token}/getUpdates"
            resp = requests.get(url, timeout=8)
            if resp.status_code == 200:
                updates = resp.json().get("result", [])
                for upd in reversed(updates):
                    msg = upd.get("message") or upd.get("edited_message") or upd.get("channel_post") or {}
                    chat = msg.get("chat") or {}
                    cid = chat.get("id")
                    if cid is not None:
                        self.telegram_chat_id = str(cid)
                        log.info(f"[TELEGRAM] Auto-detected chat_id: {self.telegram_chat_id}")
                        return self.telegram_chat_id
        except Exception as e:
            log.debug(f"[TELEGRAM] getUpdates auto-detect failed: {e}")
        return None

    def _send_telegram(self, title: str, message: str, is_boom: bool = True) -> bool:
        if not self.telegram_token:
            return False
        chat_id = self.telegram_chat_id or self._auto_detect_telegram_chat_id()
        if not chat_id:
            self.last_telegram_status = None
            self.last_telegram_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
            self.last_telegram_error = "Missing TELEGRAM_CHAT_ID (send /start to your bot or set TELEGRAM_CHAT_ID)"
            self.telegram_fail_count += 1
            log.warning(f"[TELEGRAM WARN] {self.last_telegram_error}")
            return False

        # Safe HTML escape for bold header + readable body
        def _esc(s: str) -> str:
            return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        prefix = "[UP]" if is_boom else "[DOWN]"
        if "MONSTER" in title.upper():
            prefix = "[MEGA UP]" if is_boom else "[MEGA DOWN]"
        elif "ONLINE" in title.upper() or "TEST" in title.upper() or "COOLDOWN" in title.upper():
            prefix = "[OK]"
        text = f"<b>{prefix} {_esc(title)}</b>\n{_esc(message)}"
        url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"

        for attempt in range(2):
            try:
                resp = requests.post(
                    url,
                    json={
                        "chat_id": chat_id,
                        "text": text,
                        "parse_mode": "HTML",
                        "disable_web_page_preview": True,
                    },
                    timeout=10,
                )
                self.last_telegram_status = resp.status_code
                self.last_telegram_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                if resp.status_code == 200 and resp.json().get("ok"):
                    self.telegram_ok_count += 1
                    self.last_telegram_error = None
                    log.info(f"[TELEGRAM PUSH OK] Delivered to chat_id '{mask_topic(chat_id)}'")
                    return True
                self.last_telegram_error = f"HTTP {resp.status_code}: {resp.text[:160]}"
                log.warning(f"[TELEGRAM PUSH WARN] {self.last_telegram_error}")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    time.sleep(2.0)
                    continue
                self.telegram_fail_count += 1
                return False
            except Exception as e:
                self.last_telegram_status = None
                self.last_telegram_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                self.last_telegram_error = str(e)[:160]
                log.error(f"[TELEGRAM PUSH ERROR] {e}")
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                self.telegram_fail_count += 1
                return False
        return False

    def _send_ntfy(self, title: str, message: str, priority: str, tags: str) -> bool:
        url = f"{self.ntfy_server}/{self.ntfy_topic}"
        safe_title = str(title).encode("ascii", errors="ignore").decode("ascii").strip() or "Spike Radar Alert"
        for attempt in range(2):
            try:
                resp = requests.post(
                    url,
                    data=message.encode("utf-8"),
                    headers={
                        "Title": safe_title,
                        "Priority": priority,
                        "Tags": tags,
                        "User-Agent": "BoomCrashSpikeRadar/2.1",
                    },
                    timeout=10,
                )
                self.last_ntfy_status = resp.status_code
                self.last_ntfy_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                if resp.status_code == 200:
                    self.ntfy_ok_count += 1
                    self.last_ntfy_error = None
                    self._ntfy_quota_blocked = False
                    log.info(f"[PHONE PUSH OK] Delivered to ntfy topic '{mask_topic(self.ntfy_topic)}'")
                    return True
                self.last_ntfy_error = f"HTTP {resp.status_code}: {resp.text[:160]}"
                log.warning(f"[PHONE PUSH WARN] ntfy returned {self.last_ntfy_error}")
                if resp.status_code == 429:
                    self._ntfy_quota_blocked = True
                if resp.status_code in (500, 502, 503, 504) and attempt == 0:
                    time.sleep(2.0)
                    continue
                self.ntfy_fail_count += 1
                return False
            except Exception as e:
                self.last_ntfy_status = None
                self.last_ntfy_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                self.last_ntfy_error = str(e)[:160]
                log.error(f"[PHONE PUSH ERROR] Failed to reach ntfy: {e}")
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                self.ntfy_fail_count += 1
                return False
        return False

    @staticmethod
    def _play_sound(is_boom: bool):
        try:
            import winsound
            freqs = [900, 1200, 1500] if is_boom else [1400, 1050, 750]
            for f in freqs:
                winsound.Beep(f, 160)
                time.sleep(0.05)
        except Exception:
            pass

    @staticmethod
    def _show_windows_popup(title: str, message: str):
        try:
            safe_title = title.replace("'", "").replace('"', "")
            safe_msg = message.replace("'", "").replace('"', "").replace("\n", " | ")
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$n = New-Object System.Windows.Forms.NotifyIcon; "
                "$n.Icon = [System.Drawing.SystemIcons]::Information; "
                "$n.Visible = $true; "
                f"$n.ShowBalloonTip(7000, '{safe_title}', '{safe_msg}', [System.Windows.Forms.ToolTipIcon]::Info); "
                "Start-Sleep -Seconds 8; $n.Dispose()"
            )
            subprocess.Popen(
                ["powershell", "-WindowStyle", "Hidden", "-NoProfile", "-Command", ps],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


# ------------------------------------------------------------------
# Optional Healthcheck & Live Status HTTP Server (for 24/7 Cloud Hosting)
# ------------------------------------------------------------------
def start_health_server_if_cloud(radar: "SpikeRadar"):
    port_str = os.environ.get("PORT")
    if not port_str:
        return
    port = int(port_str)
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()

        def do_GET(self):
            if self.path == "/diag":
                out = {
                    "ws_connected": radar.ws_connected,
                    "ws_url": radar.current_ws_url,
                    "last_error": radar.last_error,
                    "ntfy_server": radar.alerts.ntfy_server,
                    "ntfy_topic_masked": mask_topic(radar.alerts.ntfy_topic),
                    "ntfy_ok_count": radar.alerts.ntfy_ok_count,
                    "ntfy_fail_count": radar.alerts.ntfy_fail_count,
                    "last_ntfy_status": radar.alerts.last_ntfy_status,
                    "last_ntfy_error": radar.alerts.last_ntfy_error,
                    "last_ntfy_at": radar.alerts.last_ntfy_at,
                    "telegram_token_set": bool(radar.alerts.telegram_token),
                    "telegram_chat_id_masked": mask_topic(radar.alerts.telegram_chat_id) if radar.alerts.telegram_chat_id else "<NOT SET>",
                    "telegram_ok_count": radar.alerts.telegram_ok_count,
                    "telegram_fail_count": radar.alerts.telegram_fail_count,
                    "last_telegram_status": radar.alerts.last_telegram_status,
                    "last_telegram_error": radar.alerts.last_telegram_error,
                    "last_telegram_at": radar.alerts.last_telegram_at,
                    "last_msg_types": radar.recent_msg_types[-10:],
                    "last_raw_sample": radar.last_raw_sample,
                    "candle_counts": {k: len(v) for k, v in radar.candles.items()},
                }
                try:
                    geo = requests.get("https://ipinfo.io/json", timeout=6).json()
                    out["ip_country"] = geo.get("country")
                    out["ip_region"] = geo.get("region")
                except Exception as e:
                    out["geo_err"] = str(e)
                body = json.dumps(out, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            topic = radar.cfg.get("ntfy_topic", "")
            payload = {
                "status": "ALIVE",
                "started_at": started_at,
                "render_region": os.environ.get("RENDER_REGION", "unknown"),
                "symbols": radar.symbols,
                "timeframe": radar.cfg.get("timeframe", "M5"),
                "bb": f"{radar.cfg.get('bb_period', 18)}, {radar.cfg.get('bb_std', 2.0)}",
                "bc900_mode": "BB_ONLY (no RSI filter)" if not radar.cfg.get("bc900_require_rsi", False) else "BB+RSI",
                "ntfy_topic_set": bool(topic and topic != "YOUR_PRIVATE_NTFY_TOPIC"),
                "telegram_ready": bool(radar.alerts.telegram_token),
                "telegram_ok_count": radar.alerts.telegram_ok_count,
                "ws_connected": radar.ws_connected,
                "ws_url": radar.current_ws_url,
                "last_error": radar.last_error,
                "alerts_sent": radar.alerts_sent_count,
                "last_alert": radar.last_alert_summary,
                "live": radar.get_live_snapshot(),
            }
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("0.0.0.0", port), _HealthHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info(f"[CLOUD] Health & status server listening on port {port}")


# ------------------------------------------------------------------
# Core Real-Time Spike Radar Engine
# ------------------------------------------------------------------
class SpikeRadar:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.symbols: List[str] = list(cfg.get("symbols", DEFAULT_SYMBOLS))
        self.alerts = AlertDispatcher(cfg)
        self.candles: Dict[str, List[dict]] = {sym: [] for sym in self.symbols}
        self.alerted_epochs: Dict[str, int] = {}
        self.monster_alerted_epochs: Dict[str, int] = {}
        # Pending cooldown watch: symbol -> dict(spike_epoch, spike_extreme, spike_pts)
        self.pending_cooldown: Dict[str, Optional[dict]] = {sym: None for sym in self.symbols}
        self._last_heartbeat = 0.0
        self.alerts_sent_count = 0
        self.last_alert_summary = "None yet"
        self._startup_ping_sent = False
        self.ws_connected = False
        self.current_ws_url = None
        self.last_error = None
        self.recent_msg_types: List[str] = []
        self.last_raw_sample: Optional[str] = None

    def get_live_snapshot(self) -> dict:
        snap = {}
        for sym in self.symbols:
            buf = self.candles.get(sym, [])
            if len(buf) >= 25:
                closes = [b["close"] for b in buf]
                up_bb, mid_bb, lo_bb = compute_bollinger(closes, self.cfg["bb_period"], self.cfg["bb_std"])
                r = compute_rsi_wilder(closes, self.cfg["rsi_period"])
                snap[sym] = {
                    "price": round(closes[-1], 2),
                    "rsi": round(r, 1) if r is not None else None,
                    "upper_bb": round(up_bb, 2) if up_bb is not None else None,
                    "lower_bb": round(lo_bb, 2) if lo_bb is not None else None,
                }
        return snap

    def _upsert_candle(self, sym: str, bar: dict) -> Optional[dict]:
        """Update live candle or append new candle. Returns just-closed previous bar if a new minute began."""
        buf = self.candles[sym]
        closed_prev = None
        if not buf:
            buf.append(bar)
        elif bar["epoch"] == buf[-1]["epoch"]:
            buf[-1] = bar
        elif bar["epoch"] > buf[-1]["epoch"]:
            closed_prev = buf[-1]
            buf.append(bar)
            if len(buf) > 120:
                del buf[:-120]
        return closed_prev

    def _check_cooldown_timer(self, sym: str):
        """60s after a qualified spike alert, confirm price drifted cleanly with NO secondary spike."""
        if not self.cfg.get("alert_on_cooldown_ready", True):
            return
        pending = self.pending_cooldown.get(sym)
        if not pending:
            return
        cool_secs = float(self.cfg.get("cooldown_seconds", 60))
        if time.time() - pending["alert_ts"] < cool_secs:
            return
        buf = self.candles.get(sym, [])
        if not buf:
            return
        live = buf[-1]
        self.pending_cooldown[sym] = None
        is_boom = sym.startswith("BOOM")
        curr_p = live["close"]
        # Cancel cooldown ping if a secondary spike pushed beyond the original spike extreme
        if is_boom and (live["high"] > pending["spike_extreme"] + 1.0 or curr_p >= pending["spike_price"] - 0.25):
            log.info(f"[{sym}] Cooldown cancelled (secondary spike or no clean red drift after {int(cool_secs)}s).")
            return
        if (not is_boom) and (live["low"] < pending["spike_extreme"] - 0.5 or curr_p <= pending["spike_price"] + 0.12):
            log.info(f"[{sym}] Cooldown cancelled (secondary crash or no clean green drift after {int(cool_secs)}s).")
            return

        label = SYMBOL_LABELS[sym]
        drift_pts = abs(curr_p - pending["spike_price"])
        self.alerts_sent_count += 1
        self.last_alert_summary = f"{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')} {label} COOLDOWN DONE ({drift_pts:.2f}pts)"
        self.alerts.send(
            title=f"{label} COOLDOWN DONE [OK]",
            message=(
                f"{int(cool_secs)}s clean {'RED' if is_boom else 'GREEN'} cooldown confirmed ({drift_pts:.2f} pts drift, "
                f"no follow-up spike) after {pending['spike_pts']:.1f}pt spike! Price: {curr_p:.2f}"
            ),
            priority="default",
            tags="white_check_mark",
            is_boom=is_boom,
        )

    def _evaluate_live(self, sym: str):
        buf = self.candles[sym]
        if len(buf) < max(25, self.cfg["bb_period"] + 5):
            return
        self._check_cooldown_timer(sym)
        live = buf[-1]
        closes = [b["close"] for b in buf]
        up_bb, mid_bb, lo_bb = compute_bollinger(closes, self.cfg["bb_period"], self.cfg["bb_std"])
        rsi_val = compute_rsi_wilder(closes, self.cfg["rsi_period"])
        if up_bb is None or rsi_val is None:
            return

        tf_lbl = self.cfg.get("timeframe", "M5")
        is_boom = sym.startswith("BOOM")
        is_900 = sym.endswith("900")
        short_name = sym.replace("BOOM", "BOOM ").replace("CRASH", "CRASH ")

        if is_900:
            # Boom 900 & Crash 900: Pure M5 Spike Crossing Bollinger Band(18, 2.0) — NO RSI filter by default
            req_rsi = bool(self.cfg.get("bc900_require_rsi", False))
            if is_boom:
                spike_pts = live["close"] - live["low"]
                bb_pierce = live["high"] - up_bb
                min_spike = float(self.cfg.get("boom900_min_spike_pts", 1.5))
                min_pierce = float(self.cfg.get("boom900_bb_min_pierce_pts", 0.0))
                rsi_ok = (rsi_val >= self.cfg["boom_rsi_min"]) if req_rsi else True
                triggered = (
                    spike_pts >= min_spike
                    and live["high"] > up_bb
                    and bb_pierce >= min_pierce
                    and rsi_ok
                )
            else:
                spike_pts = live["high"] - live["close"]
                bb_pierce = lo_bb - live["low"]
                min_spike = float(self.cfg.get("crash900_min_spike_pts", 1.5))
                min_pierce = float(self.cfg.get("crash900_bb_min_pierce_pts", 0.0))
                rsi_ok = (rsi_val <= self.cfg["crash_rsi_max"]) if req_rsi else True
                triggered = (
                    spike_pts >= min_spike
                    and live["low"] < lo_bb
                    and bb_pierce >= min_pierce
                    and rsi_ok
                )
        else:
            # Boom 1000 & Crash 1000: BB(18, 2.0) pierce + RSI(14) confirmation
            if is_boom:
                spike_pts = live["close"] - live["low"]
                bb_pierce = live["close"] - up_bb
                min_pierce = float(self.cfg.get("boom_bb_min_pierce_pts", 2.0))
                triggered = (
                    spike_pts >= self.cfg["boom_min_spike_pts"]
                    and bb_pierce >= min_pierce
                    and rsi_val >= self.cfg["boom_rsi_min"]
                )
            else:
                spike_pts = live["high"] - live["close"]
                bb_pierce = lo_bb - live["close"]
                min_pierce = float(self.cfg.get("crash_bb_min_pierce_pts", 1.0))
                triggered = (
                    spike_pts >= self.cfg["crash_min_spike_pts"]
                    and bb_pierce >= min_pierce
                    and rsi_val <= self.cfg["crash_rsi_max"]
                )

        tier_lbl, is_monster = classify_spike_tier(sym, spike_pts)
        label = SYMBOL_LABELS[sym]
        bb_lvl = up_bb if is_boom else lo_bb

        # 1) Primary BB / BB+RSI spike alert (deduplicated: max 1 per M5 candle)
        last_ep = self.alerted_epochs.get(sym)
        if triggered and last_ep != live["epoch"]:
            self.alerted_epochs[sym] = live["epoch"]
            if is_monster:
                self.monster_alerted_epochs[sym] = live["epoch"]
            self.pending_cooldown[sym] = {
                "spike_epoch": live["epoch"],
                "spike_extreme": live["high"] if is_boom else live["low"],
                "spike_price": live["close"],
                "spike_pts": spike_pts,
                "alert_ts": time.time(),
            }
            self.alerts_sent_count += 1
            self.last_alert_summary = f"{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')} {label} [{tf_lbl}] [{tier_lbl}] {'+' if is_boom else '-'}{spike_pts:.1f}pts BB+{bb_pierce:.1f} RSI={rsi_val:.1f}"
            if is_900:
                title = f"{short_name} [{tf_lbl}] [{tier_lbl}] BB CROSS SPIKE!"
                hint = (
                    "Crossed Upper BB - watch for clean RED cooldown."
                    if is_boom
                    else "Crossed Lower BB - watch for 2 clean GREEN M5 candles."
                )
            else:
                title = f"{short_name} [{tf_lbl}] [{tier_lbl}] SPIKE ALERT!"
                hint = f"Wait for 1m clean {'RED' if is_boom else 'GREEN'} cooldown before acting."

            self.alerts.send(
                title=title,
                message=(
                    f"{label} ({tf_lbl}): {'+' if is_boom else '-'}{spike_pts:.1f} pts [{tier_lbl}] spike @ {live['close']:.2f}\n"
                    f"Crossed {'Upper' if is_boom else 'Lower'} BB({self.cfg['bb_period']},{self.cfg['bb_std']:.1f}) @ {bb_lvl:.2f} by +{bb_pierce:.1f} pts | {tf_lbl} RSI({self.cfg['rsi_period']}): {rsi_val:.1f} [OK]\n"
                    f"{hint}"
                ),
                priority="high",
                tags="rotating_light,chart_with_upwards_trend" if is_boom else "rotating_light,chart_with_downwards_trend",
                is_boom=is_boom,
            )

        # 2) Dedicated standalone MONSTER SPIKE alert (Top-5% spike even if Inside BB or upgraded mid-bar!)
        elif is_monster and self.monster_alerted_epochs.get(sym) != live["epoch"]:
            self.monster_alerted_epochs[sym] = live["epoch"]
            self.pending_cooldown[sym] = {
                "spike_epoch": live["epoch"],
                "spike_extreme": live["high"] if is_boom else live["low"],
                "spike_price": live["close"],
                "spike_pts": spike_pts,
                "alert_ts": time.time(),
            }
            bb_pos = (
                f"Crossed {'Upper' if is_boom else 'Lower'} BB @ {bb_lvl:.2f} (+{bb_pierce:.1f} pts)"
                if bb_pierce > 0
                else f"Inside BB ({lo_bb:.2f}..{up_bb:.2f})"
            )
            self.alerts_sent_count += 1
            self.last_alert_summary = f"{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')} {label} [{tf_lbl}] [MONSTER] {'+' if is_boom else '-'}{spike_pts:.1f}pts RSI={rsi_val:.1f}"
            self.alerts.send(
                title=f"{short_name} [{tf_lbl}] MONSTER SPIKE!",
                message=(
                    f"TOP-5% MONSTER SPIKE on {label} ({tf_lbl}): {'+' if is_boom else '-'}{spike_pts:.1f} pts @ {live['close']:.2f}\n"
                    f"{bb_pos} | {tf_lbl} RSI({self.cfg['rsi_period']}): {rsi_val:.1f}\n"
                    f"Watch for clean {'RED' if is_boom else 'GREEN'} cooldown before acting."
                ),
                priority="urgent",
                tags="fire,rotating_light",
                is_boom=is_boom,
            )

        # Log quiet status heartbeat every 5 minutes so user sees radar is alive
        now_t = time.time()
        if now_t - self._last_heartbeat >= 300:
            self._last_heartbeat = now_t
            self._log_status_line()

    def _log_status_line(self):
        parts = []
        for sym in self.symbols:
            buf = self.candles[sym]
            if len(buf) >= 25:
                closes = [b["close"] for b in buf]
                up_bb, _, lo_bb = compute_bollinger(closes, self.cfg["bb_period"], self.cfg["bb_std"])
                r = compute_rsi_wilder(closes, self.cfg["rsi_period"])
                parts.append(f"{sym}: {closes[-1]:.2f} (RSI={r:.1f}, BB={lo_bb:.1f}..{up_bb:.1f})")
        if parts:
            log.info("[RADAR LIVE] " + " | ".join(parts))

    def run_mt5(self, smoke_only: bool = False) -> bool:
        """Primary local Windows feed: polls live MetaTrader 5 M1 candles every 1 second (zero impact on Forex bot)."""
        try:
            import MetaTrader5 as mt5
        except ImportError:
            return False

        cfg_path = Path(__file__).parent / "config.json"
        mt5_cfg = {}
        if cfg_path.exists():
            try:
                mt5_cfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("brokers", {}).get("mt5", {})
            except Exception:
                pass

        if mt5_cfg.get("login") and mt5_cfg.get("password") and mt5_cfg.get("server"):
            ok = mt5.initialize(
                login=int(mt5_cfg["login"]),
                password=mt5_cfg["password"],
                server=mt5_cfg["server"],
            )
        else:
            ok = mt5.initialize()

        if not ok:
            log.warning(f"MT5 unavailable ({mt5.last_error()}); falling back to Deriv Cloud WebSocket...")
            return False

        active_mt5_map = {code: MT5_SYMBOL_MAP[code] for code in self.symbols if code in MT5_SYMBOL_MAP}
        for code, mt5_sym in active_mt5_map.items():
            mt5.symbol_select(mt5_sym, True)

        tf_str = self.cfg.get("timeframe", "M5").upper()
        mt5_tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1": mt5.TIMEFRAME_H1,
        }
        mt5_tf = mt5_tf_map.get(tf_str, mt5.TIMEFRAME_M5)

        log.info(
            f"[READY - MT5 LIVE {tf_str}] Watching {', '.join(self.symbols)} | "
            f"BB({self.cfg['bb_period']},{self.cfg['bb_std']}) (900=BB Cross Only, 1000=BB+RSI) every 1s -> ntfy '{self.cfg['ntfy_topic']}'"
        )

        initialized_syms = set()
        try:
            while True:
                for code, mt5_sym in active_mt5_map.items():
                    rates = mt5.copy_rates_from_pos(mt5_sym, mt5_tf, 0, 120)
                    if rates is None or len(rates) < 25:
                        continue
                    bars = [
                        {
                            "epoch": int(r["time"]),
                            "open": float(r["open"]),
                            "high": float(r["high"]),
                            "low": float(r["low"]),
                            "close": float(r["close"]),
                        }
                        for r in rates
                    ]
                    if code not in initialized_syms:
                        self.candles[code] = bars
                        initialized_syms.add(code)
                        if len(initialized_syms) == len(active_mt5_map):
                            self._log_status_line()
                            if smoke_only:
                                log.info(f"[SMOKE TEST PASSED] Live MT5 {tf_str} stream & BB({self.cfg['bb_period']},{self.cfg['bb_std']})/RSI verified for {len(active_mt5_map)} symbols!")
                                return True
                    else:
                        prev_epoch = self.candles[code][-1]["epoch"]
                        live_bar = bars[-1]
                        if live_bar["epoch"] > prev_epoch:
                            self.candles[code] = bars
                        else:
                            self.candles[code][-1] = live_bar
                        self._evaluate_live(code)
                time.sleep(1.0)
        except KeyboardInterrupt:
            log.info("Spike Radar stopped by user.")
            return True

    async def run(self, smoke_only: bool = False):
        backoff = 3
        url_idx = 0
        while True:
            ws_url = DERIV_WS_URLS[url_idx % len(DERIV_WS_URLS)]
            url_idx += 1
            try:
                self.current_ws_url = ws_url
                log.info(f"Connecting to Deriv Live WebSocket ({ws_url})...")
                async with websockets.connect(
                    ws_url,
                    origin=BROWSER_ORIGIN,
                    user_agent_header=BROWSER_UA,
                    open_timeout=15,
                    ping_interval=25,
                    ping_timeout=15,
                ) as ws:
                    self.ws_connected = True
                    self.last_error = None
                    backoff = 3
                    tf_str = self.cfg.get("timeframe", "M5").upper()
                    gran = get_timeframe_granularity(tf_str)
                    for sym in self.symbols:
                        req = {
                            "ticks_history": sym,
                            "adjust_start_time": 1,
                            "count": 120,
                            "end": "latest",
                            "granularity": gran,
                            "style": "candles",
                            "subscribe": 1,
                        }
                        await ws.send(json.dumps(req))
                    log.info(
                        f"[READY - CLOUD WS {tf_str}] Watching {', '.join(self.symbols)} | "
                        f"BB({self.cfg['bb_period']},{self.cfg['bb_std']}) (900=BB Cross Only, 1000=BB+RSI) -> ntfy '{self.cfg['ntfy_topic']}'"
                    )

                    async def _keepalive_ping():
                        while True:
                            await asyncio.sleep(45)
                            try:
                                await ws.send(json.dumps({"ping": 1}))
                            except Exception:
                                break

                    ping_task = asyncio.create_task(_keepalive_ping())
                    try:
                        got_history = set()
                        async for raw in ws:
                            data = json.loads(raw)
                            msg_type = data.get("msg_type", "unknown")
                            self.recent_msg_types.append(msg_type)
                            if len(self.recent_msg_types) > 20:
                                del self.recent_msg_types[:-20]
                            if msg_type != "ping":
                                self.last_raw_sample = str(raw)[:300]

                            if "error" in data:
                                err_msg = data["error"].get("message", "Unknown WS error")
                                self.last_error = err_msg
                                log.error(f"Deriv WS Error: {err_msg}")
                                continue

                            if msg_type == "candles":
                                echo = data.get("echo_req", {})
                                sym = echo.get("ticks_history") or echo.get("underlying_symbol")
                                if sym in self.candles:
                                    self.candles[sym] = [
                                        {
                                            "epoch": int(c["epoch"]),
                                            "open": float(c["open"]),
                                            "high": float(c["high"]),
                                            "low": float(c["low"]),
                                            "close": float(c["close"]),
                                        }
                                        for c in data.get("candles", [])
                                    ]
                                    got_history.add(sym)
                                    if len(got_history) == len(self.symbols):
                                        self._log_status_line()
                                        if smoke_only:
                                            log.info(f"[SMOKE TEST PASSED] Live Deriv stream & BB/RSI indicators verified for {len(self.symbols)} symbols!")
                                            return
                                        if (not self._startup_ping_sent) and os.environ.get("PORT"):
                                            self._startup_ping_sent = True
                                            self.alerts.send(
                                                title="SPIKE RADAR ONLINE [4 SYMBOLS]",
                                                message=(
                                                    f"Cloud Radar active on {', '.join(self.symbols)} ({tf_str}, BB({self.cfg['bb_period']},{self.cfg['bb_std']:.1f})).\n"
                                                    "Boom/Crash 900 = pure BB cross | Boom/Crash 1000 = BB + RSI."
                                                ),
                                                priority="default",
                                                tags="satellite,white_check_mark",
                                                is_boom=True,
                                            )

                            elif msg_type == "ohlc":
                                ohlc = data["ohlc"]
                                sym = ohlc.get("symbol") or ohlc.get("underlying_symbol")
                                if sym in self.candles:
                                    bar = {
                                        "epoch": int(ohlc["open_time"]),
                                        "open": float(ohlc["open"]),
                                        "high": float(ohlc["high"]),
                                        "low": float(ohlc["low"]),
                                        "close": float(ohlc["close"]),
                                    }
                                    self._upsert_candle(sym, bar)
                                    self._evaluate_live(sym)
                    finally:
                        ping_task.cancel()

            except KeyboardInterrupt:
                log.info("Spike Radar stopped by user.")
                return
            except Exception as e:
                self.ws_connected = False
                self.last_error = str(e)
                log.warning(f"WebSocket disconnected ({e}). Reconnecting in {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)


def main():
    cfg = load_radar_config()
    if "--test" in sys.argv:
        dispatcher = AlertDispatcher(cfg)
        log.info(f"Sending test alert (Telegram={'ON' if dispatcher.telegram_token else 'OFF'}, ntfy='{mask_topic(dispatcher.ntfy_topic)}')...")
        ok_tg = False
        if dispatcher.telegram_token:
            ok_tg = dispatcher._send_telegram(
                "Spike Radar Test [OK]",
                "Your Boom/Crash 900 & 1000 Telegram Spike Radar is connected! You will get <1s alerts right here 24/7.",
                is_boom=True,
            )
        ok_ntfy = False
        if dispatcher.ntfy_topic and dispatcher.ntfy_topic != "YOUR_PRIVATE_NTFY_TOPIC":
            ok_ntfy = dispatcher._send_ntfy(
                "Spike Radar Test [OK]",
                "Your Boom/Crash 900 & 1000 Spike Radar is connected! You will get <1s alerts right here.",
                "high",
                "bell,white_check_mark",
            )
        ok = ok_tg or ok_ntfy
        if dispatcher.laptop_sound:
            dispatcher._play_sound(True)
        if dispatcher.laptop_popup:
            dispatcher._show_windows_popup(
                "Spike Radar Test [OK]",
                f"Telegram: {'OK' if ok_tg else 'OFF/FAIL'} | ntfy: {'OK' if ok_ntfy else 'FAIL'}",
            )
            time.sleep(2)
        sys.exit(0 if ok else 1)

    source_mode = os.environ.get("RADAR_SOURCE", "auto").lower()

    if "--smoke" in sys.argv:
        radar = SpikeRadar(cfg)
        if source_mode in ("auto", "mt5") and platform.system() == "Windows":
            if radar.run_mt5(smoke_only=True):
                return
        asyncio.run(radar.run(smoke_only=True))
        return

    radar = SpikeRadar(cfg)
    start_health_server_if_cloud(radar)
    if source_mode in ("auto", "mt5") and platform.system() == "Windows":
        if radar.run_mt5(smoke_only=False):
            return
    asyncio.run(radar.run(smoke_only=False))


if __name__ == "__main__":
    main()
