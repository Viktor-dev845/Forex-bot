# Forex, Gold & Indices ICT Telegram Alert Radar (24/7 Free Cloud Setup)

This standalone scanner (`forex_ict_radar.py`) monitors **10 markets** 24/7 on Render (Free tier) and alerts your Telegram bot the moment a valid **ICT PD-Array + CISD** alignment completes on candle close:

- **Markets:** `EURUSD`, `GBPUSD`, `USDJPY`, `AUDUSD`, `GBPJPY`, `EURJPY`, `USDCHF`, `GOLD (XAUUSD)`, `NAS100`, `SP500`
- **Respective Timeframe Pairs (`HTF POI -> LTF CISD Confirmation`):**
  - `H1` -> `M5`
  - `H4` -> `M15`
  - `D1` -> `H1`
  - `W1` -> `H4`
  - `MN` -> `D1`
- **Setup Rules:**
  1. **Zone Filter:** Price enters HTF **Premium** (>= 50% of dealing range) for **Bearish** setups, or **Discount** (<= 50% of dealing range) for **Bullish** setups.
  2. **HTF PD Array inside that Zone:** Active/unmitigated **Fair Value Gap (FVG)**, **Order Block (OB)**, or **Old High / Old Low** sweep/tap.
  3. **LTF Confirmation (`CISD`):** The paired LTF closes strictly past the opening price of the opposing delivery candle series that tapped the HTF POI.

---

## Step 1: Create Your Own Free Telegram Bot (60 seconds)
1. Open **`@BotFather`** on Telegram -> send `/newbot` -> pick a name and username ending in `bot` -> copy your **Bot Token**.
2. Open your new bot on Telegram and tap **Start** (required so the bot is allowed to message you).
3. Open **`@userinfobot`** on Telegram -> copy your numeric **Id** (your `TELEGRAM_CHAT_ID`).

---

## Step 2: Deploy Free 24/7 on Render.com
1. Create/fork the GitHub repository containing `forex_ict_radar.py` and `requirements_radar.txt` (**never push private tokens or `config.json`**).
2. Log into **Render.com** -> **New +** -> **Web Service** -> connect the repo.
3. Set:
   - **Runtime:** `Python 3`
   - **Region:** `Singapore` (or `Frankfurt` / `Oregon` — Render Singapore works well with Deriv WebSocket)
   - **Plan:** `Free`
   - **Build Command:** `pip install -r requirements_radar.txt`
   - **Start Command:** `python -u forex_ict_radar.py`
4. Add **Environment Variables** in Render:
   - `TELEGRAM_BOT_TOKEN` = *(your BotFather token)*
   - `TELEGRAM_CHAT_ID` = *(your numeric Chat ID from @userinfobot)*
5. Deploy! Visit `https://YOUR-SERVICE-NAME.onrender.com/diag` to confirm `"ws_connected": true` and all 10 symbols loaded.

---

## Step 3: Keep Render Awake 24/7 (Free)
Render Free services sleep after 15 minutes without HTTP traffic:
1. Create a free account at **cron-job.org**.
2. Create a cron job pinging `https://YOUR-SERVICE-NAME.onrender.com/` every **10 minutes**.

---

## Optional Environment Variables
- `ICT_SYMBOLS` (default: all 10): e.g. `EURUSD,GBPUSD,USDJPY,AUDUSD,GBPJPY,EURJPY,USDCHF,GOLD,NAS100,SP500`
- `ICT_TF_PAIRS` (default: all 5): `H1:M5,H4:M15,D1:H1,W1:H4,MN:D1`
- `ICT_POI_COOLDOWN_SEC` (default: `14400` = 4h cooldown per HTF POI so the same zone does not repeat-spam)
- `ICT_ENTRY_LOOKBACK_LTF` (default: `8` = how many recent LTF candles can form the sweep + CISD)

---

## Quick Local Test (Optional)
```bash
set TELEGRAM_BOT_TOKEN=YOUR_TOKEN
set TELEGRAM_CHAT_ID=YOUR_CHAT_ID
python forex_ict_radar.py --test
python forex_ict_radar.py --smoke
```
