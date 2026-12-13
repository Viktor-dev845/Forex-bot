# Multi-Market H1 Sweep & Engulf Telegram Alert Radar (24/7 Free Cloud Setup)

This standalone scanner (`forex_ict_radar.py`) monitors **46 markets** across Forex, Crypto, and Global Stock Indices 24/7 on Render (Free tier) and alerts your Telegram bot on every closed **H1** candle that completes the setup:

## Active Markets (`46` Total)
- **Forex (`33`):** `AUDCAD`, `AUDCHF`, `AUDJPY`, `AUDNZD`, `AUDUSD`, `CADCHF`, `CADJPY`, `CHFJPY`, `EURAUD`, `EURCAD`, `EURCHF`, `EURGBP`, `EURJPY`, `EURNZD`, `EURUSD`, `GBPAUD`, `GBPCAD`, `GBPCHF`, `GBPJPY`, `GBPNZD`, `GBPUSD`, `NZDCAD`, `NZDCHF`, `NZDJPY`, `NZDUSD`, `USDBRL`, `USDCAD`, `USDDKK`, `USDHKD`, `USDJPY`, `USDMXN`, `USDPLN`, `USDZAR`
- **Crypto (`8`):** `BTCEUR`, `BTCUSD`, `DOGUSD`, `ETHEUR`, `ETHUSD`, `LTCUSD`, `SOLUSD`, `XRPUSD`
- **Indices (`5`):** `JPN225`, `NAS100`, `SP500`, `UK100`, `US30`

*(31 feeds stream from Deriv Public WebSocket + 15 crosses/altcoins fetch automatically from Yahoo Finance Chart JSON — zero extra libraries or API keys needed.)*

---

## Setup Rules (`H1` Timeframe — Closed Candles Only)
1. **BULLISH Setup (`BUY` Reversal):**
   - **3 consecutive bearish H1 candles** (`close < open`), **followed immediately** by a **bullish H1 candle** (`close > open`) that:
     - **Sweeps the low** of the 3rd bearish candle (`C4.low < C3.low`), **and**
     - **Engulfs** the 3rd bearish candle (`C4.open <= C3.open` and `C4.close > C3.open`).
2. **BEARISH Setup (`SELL` Reversal):**
   - **3 consecutive bullish H1 candles** (`close > open`), **followed immediately** by a **bearish H1 candle** (`close < open`) that:
     - **Sweeps the high** of the 3rd bullish candle (`C4.high > C3.high`), **and**
     - **Engulfs** the 3rd bullish candle (`C4.open >= C3.open` and `C4.close < C3.open`).

---

## Render Deployment & Reconnect Steps
1. Open the Telegram bot link (`t.me/<your_bot_username>`) on your phone and tap **Start / Restart / Unblock**.
2. In Render (**New + -> Web Service**, Language **`Python 3`**, NOT Docker):
   - **Build Command:** `pip install -r requirements_radar.txt`
   - **Start Command:** `python -u forex_ict_radar.py`
   - **Env Vars:** `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`
3. Keep awake 24/7 on **cron-job.org** every **`10` minutes** pointing to `https://YOUR-SERVICE.onrender.com/`.

## Optional Environment Variables
- `REQUIRE_FULL_RANGE_ENGULF=true` — optional stricter filter requiring `C4` to also engulf `C3`'s outer high & low wick range (default `false`: fires on Body Engulf + Sweep, and tags `FULL_RANGE_ENGULF` / `CLOSE_BEYOND_EXTREME` / `BODY_ENGULF` in every Telegram message).
- `ICT_SYMBOLS` — custom comma-separated subset of symbols (default: all `46`).
- `RADAR_STRATEGY=ICT_PD_CISD` — switches back to the earlier multi-timeframe ICT strategy if ever desired.
