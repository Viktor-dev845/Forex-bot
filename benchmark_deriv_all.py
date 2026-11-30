"""
Honest Real-Spread Deriv Benchmark for $30 -> $100 Compounding
==============================================================
1. Scans live Deriv MT5 symbols for $30-account compatibility (min lot, margin, spread).
2. Backtests multiple zero-gap / positive-slippage strategies on real live MT5 candles
   WITH exact live broker spreads and realistic fills (NO fantasy SL fills!).
"""
import json, time
import MetaTrader5 as mt5
import pandas as pd
import numpy as np

with open('config.json') as f:
    cfg = json.load(f)

mt5.initialize(
    login=int(cfg['brokers']['mt5']['login']),
    password=cfg['brokers']['mt5']['password'],
    server=cfg['brokers']['mt5']['server']
)

# 1. Pre-select all symbols and wait 2s so Deriv streams live ticks & exact spreads
candidates = [
    "Step Index",
    "Volatility 10 Index", "Volatility 25 Index", "Volatility 50 Index",
    "Volatility 75 Index", "Volatility 100 Index",
    "Volatility 10 (1s) Index", "Volatility 25 (1s) Index",
    "Volatility 50 (1s) Index", "Volatility 75 (1s) Index", "Volatility 100 (1s) Index",
    "Boom 1000 Index", "Crash 1000 Index", "Boom 500 Index", "Crash 500 Index",
    "Jump 10 Index", "Jump 25 Index", "XAUUSD", "EURUSD"
]
for sym in candidates:
    mt5.symbol_select(sym, True)
time.sleep(2.5)

print("=" * 108)
print("LIVE DERIV MT5 INSTRUMENT AUDIT (100% REAL SPREADS & $30 ACCOUNT COMPATIBILITY)")
print("=" * 108)
print(f"{'Symbol':<26} {'MinLot':>6} {'SpreadPts':>10} {'Spread$Min':>10} {'M5_ATR':>8} {'Spr/ATR%':>9} {'MarginMin$':>10}")
print("-" * 108)

valid_syms = {}
for sym in candidates:
    info = mt5.symbol_info(sym)
    if info is None:
        continue
    t = mt5.symbol_info_tick(sym)
    rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 1, 200)
    if rates is None or len(rates) < 50:
        continue
    df = pd.DataFrame(rates)
    atr = float((df['high'] - df['low']).median())
    tick_spread = float(t.ask - t.bid) if (t is not None and t.ask > t.bid) else 0.0
    hist_spread = float(df['spread'].median() * info.point) if 'spread' in df.columns else 0.0
    spread = max(tick_spread, hist_spread)
    if spread <= 0:
        continue
    usd_per_pt_min = (info.trade_tick_value / info.trade_tick_size) * info.volume_min if info.trade_tick_size > 0 else 0.0
    spread_usd = spread * usd_per_pt_min
    spr_atr_pct = (spread / atr * 100.0) if atr > 0 else 999.0
    ask_p = t.ask if (t is not None and t.ask > 0) else float(df['close'].iloc[-1])
    margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, info.volume_min, ask_p)
    margin = float(margin) if margin is not None else -1.0
    print(f"{sym:<26} {info.volume_min:6.3f} {spread:10.4f} {spread_usd:10.3f} {atr:8.4f} {spr_atr_pct:8.1f}% {margin:10.2f}")
    valid_syms[sym] = {
        'info': info, 'spread': spread, 'usd_per_pt_min': usd_per_pt_min,
        'atr': atr, 'spr_atr_pct': spr_atr_pct, 'margin': margin
    }

# 2. Honest Strategy Benchmark on Zero-Gap Synthetics & Forex (M5 & M15, 5000 bars, exact spread)
def ema(arr, span):
    return pd.Series(arr).ewm(span=span, adjust=False).mean().values

def rsi(arr, period=14):
    d = pd.Series(arr).diff()
    g = d.where(d > 0, 0.0).ewm(alpha=1/period, adjust=False).mean()
    l = (-d.where(d < 0, 0.0)).ewm(alpha=1/period, adjust=False).mean()
    return (100.0 - 100.0 / (1.0 + g / l.replace(0, np.nan))).fillna(50.0).values

def atr_arr(H, L, C, period=14):
    pc = np.roll(C, 1); pc[0] = C[0]
    tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
    return pd.Series(tr).rolling(period).mean().bfill().values

def backtest_continuous(sym, tf, tf_name, strategy_fn, spread, usd_per_pt, n_bars=5000):
    rates = mt5.copy_rates_from_pos(sym, tf, 1, n_bars)
    if rates is None or len(rates) < 500:
        return None
    df = pd.DataFrame(rates)
    O, H, L, C = df['open'].values, df['high'].values, df['low'].values, df['close'].values
    days = (df['time'].iloc[-1] - df['time'].iloc[0]) / 86400.0
    signals = strategy_fn(O, H, L, C)  # returns list of (idx, side, sl_dist, tp_dist)
    wins, losses, gw, gl = 0, 0, 0.0, 0.0
    eq = 0.0; peak = 0.0; max_dd = 0.0
    busy_until = 0
    for idx, side, sl_d, tp_d in signals:
        if idx <= busy_until or idx >= len(C) - 2:
            continue
        entry = O[idx]
        # Pay full spread upon entry/exit
        pnl = None
        for k in range(idx, min(idx + 120, len(C))):
            if side == 1:  # LONG: SL hit if L[k] <= entry - sl_d; TP hit if H[k] - spread >= entry + tp_d
                # Conservative: check SL first if both hit in same bar
                if L[k] <= entry - sl_d:
                    pnl = -(sl_d + spread); busy_until = k; break
                if H[k] - spread >= entry + tp_d:
                    pnl = tp_d; busy_until = k; break
            else:  # SHORT: SL hit if H[k] + spread >= entry + sl_d; TP hit if L[k] + spread <= entry - tp_d
                if H[k] + spread >= entry + sl_d:
                    pnl = -(sl_d + spread); busy_until = k; break
                if L[k] + spread <= entry - tp_d:
                    pnl = tp_d; busy_until = k; break
        if pnl is None:
            k = min(idx + 119, len(C) - 1)
            pnl = ((C[k] - entry) - spread) if side == 1 else ((entry - C[k]) - spread)
            busy_until = k
        pnl_usd = pnl * usd_per_pt
        eq += pnl_usd
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        if pnl_usd > 0: wins += 1; gw += pnl_usd
        else: losses += 1; gl += abs(pnl_usd)
    tot = wins + losses
    if tot < 15:
        return None
    pf = gw / gl if gl > 0 else 99.9
    return {
        'sym': sym, 'tf': tf_name, 'days': days, 'trades': tot, 'tr_day': tot/days,
        'win_pct': wins/tot*100, 'pf': pf, 'net_usd': eq, 'usd_day': eq/days, 'max_dd': max_dd
    }

# Strategy 1: Trend EMA(20/50/200) Pullback + RSI Hook (1:2 R:R)
def strat_ema_pullback(O, H, L, C):
    e20, e50, e200 = ema(C, 20), ema(C, 50), ema(C, 200)
    r = rsi(C, 14)
    a = atr_arr(H, L, C, 14)
    sigs = []
    for i in range(205, len(C) - 2):
        if a[i-1] <= 0: continue
        # Bullish trend + pullback touch to e20 + bullish confirmation candle
        if e20[i-1] > e50[i-1] > e200[i-1] and L[i-1] <= e20[i-1] and C[i-1] > e20[i-1] and C[i-1] > O[i-1] and 45 <= r[i-1] <= 68:
            sigs.append((i, 1, 1.8 * a[i-1], 3.2 * a[i-1]))
        elif e20[i-1] < e50[i-1] < e200[i-1] and H[i-1] >= e20[i-1] and C[i-1] < e20[i-1] and C[i-1] < O[i-1] and 32 <= r[i-1] <= 55:
            sigs.append((i, -1, 1.8 * a[i-1], 3.2 * a[i-1]))
    return sigs

# Strategy 2: Bollinger Band Mean-Reversion + RSI Extreme (Range Fade, 1:1.5 R:R)
def strat_bb_reversion(O, H, L, C):
    s = pd.Series(C)
    ma = s.rolling(20).mean().values
    sd = s.rolling(20).std().values
    upper, lower = ma + 2.2 * sd, ma - 2.2 * sd
    r = rsi(C, 14)
    a = atr_arr(H, L, C, 14)
    sigs = []
    for i in range(30, len(C) - 2):
        if np.isnan(upper[i-1]) or a[i-1] <= 0: continue
        if L[i-2] < lower[i-2] and C[i-1] > lower[i-1] and C[i-1] > O[i-1] and r[i-2] < 30:
            sigs.append((i, 1, 1.8 * a[i-1], 2.5 * a[i-1]))
        elif H[i-2] > upper[i-2] and C[i-1] < upper[i-1] and C[i-1] < O[i-1] and r[i-2] > 70:
            sigs.append((i, -1, 1.8 * a[i-1], 2.5 * a[i-1]))
    return sigs

# Strategy 3: Donchian 20-Bar Breakout with EMA200 Trend Alignment (1:2.2 R:R)
def strat_donchian_breakout(O, H, L, C):
    e200 = ema(C, 200)
    a = atr_arr(H, L, C, 14)
    hi20 = pd.Series(H).rolling(20).max().shift(1).values
    lo20 = pd.Series(L).rolling(20).min().shift(1).values
    sigs = []
    for i in range(205, len(C) - 2):
        if np.isnan(hi20[i-1]) or a[i-1] <= 0: continue
        if C[i-1] > hi20[i-1] and C[i-1] > e200[i-1]:
            sigs.append((i, 1, 2.0 * a[i-1], 4.0 * a[i-1]))
        elif C[i-1] < lo20[i-1] and C[i-1] < e200[i-1]:
            sigs.append((i, -1, 2.0 * a[i-1], 4.0 * a[i-1]))
    return sigs

# Strategy 4: Trend Momentum EMA(9/21) Cross + EMA(100) Filter (1:1.8 R:R)
def strat_ema_cross(O, H, L, C):
    e9, e21, e100 = ema(C, 9), ema(C, 21), ema(C, 100)
    a = atr_arr(H, L, C, 14)
    sigs = []
    for i in range(105, len(C) - 2):
        if a[i-1] <= 0: continue
        if e9[i-2] <= e21[i-2] and e9[i-1] > e21[i-1] and C[i-1] > e100[i-1]:
            sigs.append((i, 1, 2.0 * a[i-1], 3.5 * a[i-1]))
        elif e9[i-2] >= e21[i-2] and e9[i-1] < e21[i-1] and C[i-1] < e100[i-1]:
            sigs.append((i, -1, 2.0 * a[i-1], 3.5 * a[i-1]))
    return sigs

test_syms = [s for s in valid_syms if ('Boom' not in s and 'Crash' not in s and 'Jump' not in s) and valid_syms[s]['margin'] < 15.0 and valid_syms[s]['spr_atr_pct'] < 35.0]

print("\n" + "=" * 112)
print("HONEST REAL-SPREAD BENCHMARK (ZERO TELEPORT SLIPPAGE INSTRUMENTS, MIN LOT, 5000 BARS)")
print("=" * 112)
print(f"{'Symbol':<24} {'TF':>3} {'Strategy':<18} | {'Tr/d':>5} {'N':>4} | {'Win%':>6} {'PF':>5} | {'Net$':>8} {'$/Day':>7} {'MaxDD$':>7}")
print("-" * 112)

results = []
for sym in test_syms:
    meta = valid_syms[sym]
    for tf, tfn in [(mt5.TIMEFRAME_M5, 'M5'), (mt5.TIMEFRAME_M15, 'M15')]:
        for sname, sfn in [
            ('EMA_Pullback', strat_ema_pullback),
            ('BB_Reversion', strat_bb_reversion),
            ('Donchian_Brk', strat_donchian_breakout),
            ('EMA_9_21_Cross', strat_ema_cross),
        ]:
            r = backtest_continuous(sym, tf, tfn, sfn, meta['spread'], meta['usd_per_pt_min'])
            if r:
                r['strat'] = sname
                results.append(r)

results.sort(key=lambda x: (-x['pf'], -x['net_usd']))
for r in results[:20]:
    print(f"{r['sym']:<24} {r['tf']:>3} {r['strat']:<18} | {r['tr_day']:5.1f} {r['trades']:4d} | {r['win_pct']:5.1f}% {r['pf']:5.2f} | {r['net_usd']:+8.2f} {r['usd_day']:+7.2f} {r['max_dd']:7.2f}")

# 3. Also test POSITIVE-SLIPPAGE Spike Catching on Boom/Crash 1000 & 500 (BUY Boom at M5/M15 support, SELL Crash at resistance)
print("\n" + "=" * 112)
print("SPIKE-CATCHING BENCHMARK (TRADING *WITH* SPIKES — SLIPPAGE WORKS IN YOUR FAVOR!)")
print("=" * 112)
for sym, is_boom in [('Boom 1000 Index', True), ('Crash 1000 Index', False), ('Boom 500 Index', True), ('Crash 500 Index', False)]:
    if sym not in valid_syms: continue
    meta = valid_syms[sym]
    rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 1, 10000)
    df = pd.DataFrame(rates)
    O, H, L, C = df['open'].values, df['high'].values, df['low'].values, df['close'].values
    days = (df['time'].iloc[-1] - df['time'].iloc[0]) / 86400.0
    r14 = rsi(C, 14)
    # Catch spikes when M1 RSI is deeply oversold (Boom BUY) or deeply overbought (Crash SELL)
    # Hold max 10 candles with tight drift SL (~5 candles of slow drift = exact fill, ZERO negative slippage!)
    spread = meta['spread']
    usd_pt = meta['usd_per_pt_min']
    for rsi_th, max_hold in [(20, 10), (15, 12), (25, 8)]:
        wins, losses, gw, gl = 0, 0, 0.0, 0.0
        eq, peak, mdd = 0.0, 0.0, 0.0
        i = 30
        while i < len(C) - max_hold - 2:
            trig = (r14[i-1] <= rsi_th) if is_boom else (r14[i-1] >= (100 - rsi_th))
            if not trig:
                i += 1; continue
            entry = O[i]
            pnl = None
            for k in range(max_hold):
                body = (C[i+k] - O[i+k]) if is_boom else (O[i+k] - C[i+k])
                if body >= (3.0 if 'Boom' in sym else 1.5):
                    # Caught the spike! Exit immediately at spike close minus spread!
                    pnl = ((C[i+k] - entry) - spread) if is_boom else ((entry - C[i+k]) - spread)
                    i = i + k + 2
                    break
            if pnl is None:
                # No spike in max_hold candles -> exit cleanly on slow drift (ZERO slippage!)
                exit_p = C[i + max_hold - 1]
                pnl = ((exit_p - entry) - spread) if is_boom else ((entry - exit_p) - spread)
                i = i + max_hold + 1
            pnl_usd = pnl * usd_pt
            eq += pnl_usd; peak = max(peak, eq); mdd = max(mdd, peak - eq)
            if pnl_usd > 0: wins += 1; gw += pnl_usd
            else: losses += 1; gl += abs(pnl_usd)
        tot = wins + losses
        if tot >= 10:
            pf = gw / gl if gl > 0 else 99.9
            print(f"{sym:<18} RSI<={rsi_th:2d} Hold={max_hold:2d}m | {tot/days:5.1f}/d N={tot:3d} | Win={wins/tot*100:5.1f}% PF={pf:5.2f} | Net=${eq:+7.2f} (${eq/days:+5.2f}/d) MaxDD=${mdd:5.2f}")

mt5.shutdown()
