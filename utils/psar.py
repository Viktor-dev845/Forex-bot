import numpy as np

def calculate_psar(high, low, close, step=0.02, max_step=0.20):
    """
    Robust, pure-numpy Parabolic SAR implementation.
    Guaranteed zero pandas Series index alignment bugs or exceptions.
    Returns:
        dict:
          - 'bullish': True if dot is below candle (bullish momentum)
          - 'bearish': True if dot is above candle (bearish momentum)
          - 'sar': current SAR price level (float)
          - 'dot_count': number of consecutive dots on current side (int, 1 = fresh flip!)
    """
    high_arr = np.asarray(high, dtype=np.float64)
    low_arr = np.asarray(low, dtype=np.float64)
    close_arr = np.asarray(close, dtype=np.float64)
    n = len(close_arr)
    if n < 5:
        return {'bullish': True, 'bearish': True, 'sar': float(close_arr[-1]) if n > 0 else 0.0, 'dot_count': 1}

    psar = np.zeros(n)
    is_bullish_arr = np.zeros(n, dtype=bool)

    is_up = close_arr[1] >= close_arr[0]
    af = step
    ep_high = max(high_arr[0], high_arr[1])
    ep_low = min(low_arr[0], low_arr[1])
    psar[0] = ep_low if is_up else ep_high
    psar[1] = ep_low if is_up else ep_high
    is_bullish_arr[0] = is_up
    is_bullish_arr[1] = is_up

    for i in range(2, n):
        if is_up:
            psar[i] = psar[i-1] + af * (ep_high - psar[i-1])
            if low_arr[i] < psar[i]:
                is_up = False
                psar[i] = ep_high
                ep_low = low_arr[i]
                af = step
            else:
                if high_arr[i] > ep_high:
                    ep_high = high_arr[i]
                    af = min(af + step, max_step)
                if low_arr[i-1] < psar[i]:
                    psar[i] = low_arr[i-1]
                if low_arr[i-2] < psar[i]:
                    psar[i] = low_arr[i-2]
        else:
            psar[i] = psar[i-1] - af * (psar[i-1] - ep_low)
            if high_arr[i] > psar[i]:
                is_up = True
                psar[i] = ep_low
                ep_high = high_arr[i]
                af = step
            else:
                if low_arr[i] < ep_low:
                    ep_low = low_arr[i]
                    af = min(af + step, max_step)
                if high_arr[i-1] > psar[i]:
                    psar[i] = high_arr[i-1]
                if high_arr[i-2] > psar[i]:
                    psar[i] = high_arr[i-2]

        is_bullish_arr[i] = is_up

    streak = 1
    current_regime = is_bullish_arr[-1]
    for i in range(n - 2, -1, -1):
        if is_bullish_arr[i] == current_regime:
            streak += 1
        else:
            break

    return {
        'bullish': bool(current_regime),
        'bearish': not bool(current_regime),
        'sar': round(float(psar[-1]), 4),
        'dot_count': int(streak)
    }
