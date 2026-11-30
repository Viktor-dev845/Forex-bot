import sys, os
sys.path.insert(0, os.path.abspath("."))
import json
import pandas as pd
import numpy as np
from strategies.step_index_strategy import StepIndexStrategy

config = json.load(open("config.json"))
strat = StepIndexStrategy(config)

# 1. Test get_exit_levels for Forex pairs
tp_buy, sl_buy = strat.get_exit_levels(1.08500, "BUY", symbol="EURUSD")
print(f"EURUSD BUY: Entry=1.08500, TP={tp_buy}, SL={sl_buy}")
assert tp_buy > 1.08500 and sl_buy < 1.08500, "Forex BUY exit levels incorrect"

tp_sell, sl_sell = strat.get_exit_levels(1.08500, "SELL", symbol="EURUSD")
print(f"EURUSD SELL: Entry=1.08500, TP={tp_sell}, SL={sl_sell}")
assert tp_sell < 1.08500 and sl_sell > 1.08500, "Forex SELL exit levels incorrect"

# 2. Test analyze for Forex pair with 1H + 5M PSAR
# Create synthetic 1H uptrend candles (dots below price)
h1_closes = [1.0800 + i * 0.0010 for i in range(25)]
df_h1 = pd.DataFrame({
    'Open': [c - 0.0005 for c in h1_closes],
    'High': [c + 0.0008 for c in h1_closes],
    'Low': [c - 0.0008 for c in h1_closes],
    'Close': h1_closes
})

# Create 5M candles pulling back then printing lower wick + green candle
m5_closes = [1.0950 - i * 0.0005 for i in range(15)] + [1.0900, 1.0910, 1.0925]
df_m5 = pd.DataFrame({
    'Open': [c - 0.0002 for c in m5_closes],
    'High': [c + 0.0005 for c in m5_closes],
    'Low': [c - 0.0008 for c in m5_closes],  # Has lower wicks!
    'Close': m5_closes
})

sig = strat.analyze(current_rsi=45.0, current_price=1.0925, df=df_m5, df_h1=df_h1, symbol="EURUSD")
print(f"EURUSD Analysis Signal: {sig}")

print("ALL TESTS PASSED SUCCESSFULLY!")
