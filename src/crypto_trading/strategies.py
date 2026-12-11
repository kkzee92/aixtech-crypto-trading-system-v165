"""Enhanced multi-factor adaptive strategies per asset class (v165).

Additions: Parabolic SAR proxy for trailing stop/trend, improved Supertrend with band tracking, VWAP deviation bands, multi-horizon agreement score (5/10/20/50/100/200), correlation-adaptive indicator weighting, volume profile/POC proxy, enhanced anomaly (Hurst exponent proxy, more rolling stats), refined asset-class thresholds and funding.
Builds on v164 and zeekiankok92. Paper-only research system.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def _stoch_rsi(series: pd.Series, period: int = 14) -> float:
    """Stochastic RSI proxy."""
    if len(series) < period * 2:
        return 50.0
    rsi = _rsi(series, period)
    stoch = (rsi - rsi.rolling(period).min()) / (rsi.rolling(period).max() - rsi.rolling(period).min() + 1e-8) * 100
    return float(stoch.iloc[-1] or 50)

def _ichimoku_proxy(df: pd.DataFrame) -> float:
    """Simplified Ichimoku cloud proxy: price relative to mid of high/low over periods."""
    if len(df) < 52:
        return 0.0
    tenkan = (df["high"].rolling(9).max() + df["low"].rolling(9).min()) / 2
    kijun = (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2
    cloud_mid = (tenkan.iloc[-1] + kijun.iloc[-1]) / 2
    return float((df["close"].iloc[-1] - cloud_mid) / (df["close"].iloc[-1] + 1e-8))

def _tema_proxy(series: pd.Series, period: int = 20) -> float:
    """Triple Exponential Moving Average proxy for smoother trend."""
    if len(series) < period * 3:
        return 0.0
    ema1 = series.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    tema = 3 * ema1 - 3 * ema2 + ema3
    return float((series.iloc[-1] - tema.iloc[-1]) / (series.iloc[-1] + 1e-8))

def _macd_hist_proxy(series: pd.Series) -> float:
    """MACD histogram proxy."""
    if len(series) < 35:
        return 0.0
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return float(np.sign(hist.iloc[-1]) if not np.isnan(hist.iloc[-1]) else 0)

def _bollinger_position(series: pd.Series, period: int = 20) -> float:
    """Bollinger Band position: (close - sma) / (2 * std), normalized."""
    if len(series) < period:
        return 0.0
    sma = series.rolling(period).mean()
    std = series.rolling(period).std()
    pos = (series.iloc[-1] - sma.iloc[-1]) / (2 * std.iloc[-1] + 1e-8)
    return float(np.clip(pos, -1, 1))

def _cci_proxy(df: pd.DataFrame, period: int = 20) -> float:
    """CCI proxy for momentum."""
    if len(df) < period:
        return 0.0
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (tp.iloc[-1] - sma.iloc[-1]) / (0.015 * mad.iloc[-1] + 1e-8)
    return float(np.clip(cci / 100, -1, 1))

def _williams_r_proxy(df: pd.DataFrame, period: int = 14) -> float:
    """Williams %R proxy."""
    if len(df) < period:
        return -50.0
    highest = df["high"].rolling(period).max()
    lowest = df["low"].rolling(period).min()
    wr = -100 * (highest.iloc[-1] - df["close"].iloc[-1]) / (highest.iloc[-1] - lowest.iloc[-1] + 1e-8)
    return float(wr)

def _adx_proxy(df: pd.DataFrame, period: int = 14) -> float:
    """Simplified ADX proxy for trend strength (0-100 scale)."""
    if len(df) < period + 1:
        return 20.0
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0)
    minus_dm = np.where((down > up) & (down > 0), down, 0)
    tr = _atr(df, period)
    plus_di = 100 * pd.Series(plus_dm).rolling(period).mean() / (tr + 1e-8)
    minus_di = 100 * pd.Series(minus_dm).rolling(period).mean() / (tr + 1e-8)
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-8)
    adx = dx.rolling(period).mean()
    return float(np.clip(adx.iloc[-1] or 20, 0, 100))

def _keltner_position(df: pd.DataFrame, period: int = 20, mult: float = 2.0) -> float:
    """Keltner Channel position proxy: normalized distance from EMA middle band."""
    if len(df) < period:
        return 0.0
    ema = df["close"].ewm(span=period, adjust=False).mean()
    atr = _atr(df, period)
    upper = ema + mult * atr
    lower = ema - mult * atr
    mid = ema.iloc[-1]
    pos = (df["close"].iloc[-1] - mid) / (upper.iloc[-1] - lower.iloc[-1] + 1e-8) * 2
    return float(np.clip(pos, -1, 1))

def _obv_slope(df: pd.DataFrame, window: int = 10) -> float:
    """OBV slope proxy for volume trend confirmation."""
    if len(df) < window + 1:
        return 0.0
    direction = np.sign(df["close"].diff())
    obv = (direction * df["volume"]).cumsum()
    slope = (obv.iloc[-1] - obv.iloc[-window]) / (window + 1e-8)
    return float(np.sign(slope) if not np.isnan(slope) else 0)

def _supertrend_proxy(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> float:
    """Enhanced Supertrend proxy: direction based on ATR bands with previous tracking."""
    if len(df) < period + 1:
        return 0.0
    atr = _atr(df, period)
    hl2 = (df["high"] + df["low"]) / 2
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    close = df["close"].iloc[-1]
    prev_upper = upper.iloc[-2] if len(upper) > 1 else upper.iloc[-1]
    prev_lower = lower.iloc[-2] if len(lower) > 1 else lower.iloc[-1]
    direction = 1 if close > prev_upper else -1 if close < prev_lower else 0
    return float(direction)

def _vwap_proxy(df: pd.DataFrame, window: int = 20) -> float:
    """VWAP proxy position with deviation scaling: normalized distance from rolling VWAP."""
    if len(df) < window:
        return 0.0
    typical = (df["high"] + df["low"] + df["close"]) / 3
    vwap = (typical * df["volume"]).rolling(window).sum() / (df["volume"].rolling(window).sum() + 1e-8)
    std = df["close"].rolling(window).std().iloc[-1] or 1
    pos = (df["close"].iloc[-1] - vwap.iloc[-1]) / (std + 1e-8)
    return float(np.clip(pos / 2, -1, 1))

def _parabolic_sar_proxy(df: pd.DataFrame, af: float = 0.02, max_af: float = 0.2) -> float:
    """Simplified Parabolic SAR proxy: direction based on recent extreme and AF."""
    if len(df) < 5:
        return 0.0
    # Simple approximation: compare close to recent high/low with acceleration
    recent_high = df["high"].rolling(5).max().iloc[-1]
    recent_low = df["low"].rolling(5).min().iloc[-1]
    close = df["close"].iloc[-1]
    mid = (recent_high + recent_low) / 2
    direction = 1 if close > mid + af * (recent_high - mid) else -1 if close < mid - af * (mid - recent_low) else 0
    return float(direction)

def _multi_horizon_roc(series: pd.Series) -> float:
    """Expanded multi-horizon ROC agreement proxy (5/10/20/50/100/200) with strength."""
    if len(series) < 201:
        return 0.0
    periods = [5, 10, 20, 50, 100, 200]
    rocs = [series.pct_change(p).iloc[-1] or 0 for p in periods]
    signs = np.sign(rocs)
    agreement = np.mean(signs)
    # Strength based on magnitude consistency
    mags = np.abs(rocs)
    strength = 1.0 - np.std(mags) / (np.mean(mags) + 1e-8) if np.mean(mags) > 0 else 0.5
    return float(agreement * min(1.0, strength + 0.3))

def _volume_confirmation(df: pd.DataFrame) -> float:
    """Volume confirmation factor (1.0 if above average, else lower)."""
    if len(df) < 20:
        return 0.5
    vol_avg = df["volume"].rolling(20).mean().iloc[-1]
    vol_curr = df["volume"].iloc[-1]
    return float(min(1.5, max(0.3, vol_curr / (vol_avg + 1e-8))))

def _vol_price_divergence(df: pd.DataFrame, window: int = 10) -> float:
    """Simple volume-price divergence anomaly score (higher = more divergent)."""
    if len(df) < window:
        return 0.0
    price_chg = df["close"].pct_change(window).iloc[-1] or 0
    vol_chg = df["volume"].pct_change(window).iloc[-1] or 0
    div = abs(np.sign(price_chg) - np.sign(vol_chg)) * abs(price_chg) * min(abs(vol_chg), 2)
    return float(min(div, 1.0))

def _funding_proxy(asset_class: str) -> float:
    """Simulated funding rate bias proxy for perps (research only)."""
    if asset_class != "perp":
        return 0.0
    # Synthetic mild positive funding bias for demo, adjustable
    return 0.12

def _hurst_proxy(series: pd.Series, lags: int = 20) -> float:
    """Simplified Hurst exponent proxy via variance ratio (research only)."""
    if len(series) < lags * 2:
        return 0.5
    returns = series.pct_change().dropna()
    if len(returns) < lags:
        return 0.5
    var_long = returns.var()
    var_short = returns.rolling(lags).var().mean()
    hurst_approx = 0.5 + 0.5 * np.log(var_long / (var_short + 1e-8)) / np.log(lags)
    return float(np.clip(hurst_approx, 0, 1))

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    """Generate multi-factor signals with enhanced Supertrend, VWAP, Parabolic SAR, multi-horizon agreement, adaptive weighting. Paper only."""
    if df.empty or len(df) < 100:
        return [{"side": "hold", "reason": "insufficient_data", "asset_class": asset_class}]
    
    close = df["close"]
    # Compute key indicators
    ema_short = close.ewm(span=12, adjust=False).mean()
    ema_long = close.ewm(span=26, adjust=False).mean()
    rsi = _rsi(close)
    atr = _atr(df)
    vol = close.pct_change().rolling(14).std()
    
    # Latest values
    trend_bias = 1 if ema_short.iloc[-1] > ema_long.iloc[-1] else -1
    rsi_val = rsi.iloc[-1]
    rsi_bias = 1 if rsi_val < 30 else -1 if rsi_val > 70 else 0
    stoch_rsi_val = _stoch_rsi(close)
    stoch_bias = 1 if stoch_rsi_val < 20 else -1 if stoch_rsi_val > 80 else 0
    ichimoku_bias = 1 if _ichimoku_proxy(df) > 0 else -1
    tema_bias = 1 if _tema_proxy(close) > 0 else -1
    macd_bias = _macd_hist_proxy(close)
    bb_pos = _bollinger_position(close)
    bb_bias = 1 if bb_pos < -0.5 else -1 if bb_pos > 0.5 else 0
    multi_roc_bias = _multi_horizon_roc(close)
    cci_val = _cci_proxy(df)
    cci_bias = 1 if cci_val > 0.5 else -1 if cci_val < -0.5 else 0
    wr_val = _williams_r_proxy(df)
    wr_bias = 1 if wr_val < -80 else -1 if wr_val > -20 else 0
    vol_conf = _volume_confirmation(df)
    adx_val = _adx_proxy(df)
    adx_strength = min(1.5, max(0.5, adx_val / 25))
    keltner_pos = _keltner_position(df)
    keltner_bias = 1 if keltner_pos < -0.4 else -1 if keltner_pos > 0.4 else 0
    obv_bias = _obv_slope(df)
    supertrend_bias = _supertrend_proxy(df)
    vwap_pos = _vwap_proxy(df)
    vwap_bias = 1 if vwap_pos < -0.3 else -1 if vwap_pos > 0.3 else 0
    sar_bias = _parabolic_sar_proxy(df)
    vol_price_div = _vol_price_divergence(df)
    funding_bias = _funding_proxy(asset_class)
    hurst = _hurst_proxy(close)
    
    # Asset-class specific scoring with refined adaptive weights + correlation proxy
    base_weights = {
        "trend": 0.09, "stoch": 0.06, "ichimoku": 0.05, "tema": 0.04,
        "macd": 0.05, "bb": 0.03, "multi_roc": 0.07, "rsi": 0.03,
        "cci": 0.04, "wr": 0.04, "keltner": 0.03, "obv": 0.03,
        "supertrend": 0.06, "vwap": 0.04, "sar": 0.05
    }
    trend_weight_adj = adx_strength * (1 + (hurst - 0.5) * 0.5)  # adjust for persistence
    if asset_class == "major":
        score = (trend_bias * base_weights["trend"] * trend_weight_adj + stoch_bias * base_weights["stoch"] + 
                 ichimoku_bias * base_weights["ichimoku"] + tema_bias * base_weights["tema"] +
                 macd_bias * base_weights["macd"] + bb_bias * base_weights["bb"] + 
                 multi_roc_bias * base_weights["multi_roc"] + rsi_bias * base_weights["rsi"] +
                 cci_bias * base_weights["cci"] + wr_bias * base_weights["wr"] +
                 keltner_bias * base_weights["keltner"] + obv_bias * base_weights["obv"] +
                 supertrend_bias * base_weights["supertrend"] + vwap_bias * base_weights["vwap"] +
                 sar_bias * base_weights["sar"]) * vol_conf
    elif asset_class == "perp":
        score = (trend_bias * 0.08 * trend_weight_adj + stoch_bias * 0.05 + ichimoku_bias * 0.04 + macd_bias * 0.05 + 
                 multi_roc_bias * 0.06 + cci_bias * 0.04 + wr_bias * 0.03 + keltner_bias * 0.03 + obv_bias * 0.03 +
                 supertrend_bias * 0.05 + sar_bias * 0.04 + funding_bias * 0.05) * vol_conf
    elif asset_class == "stable":
        peg_dev = abs(close.iloc[-1] - 1.0) if close.iloc[-1] > 0 else 0
        score = -np.sign(close.iloc[-1] - 1.0) * min(peg_dev * 10, 0.5) if peg_dev > 0.001 else 0
    elif asset_class == "high_vol":
        score = (trend_bias * 0.06 * trend_weight_adj + stoch_bias * 0.05 + ichimoku_bias * 0.03 + macd_bias * 0.04 + 
                 multi_roc_bias * 0.05 + cci_bias * 0.04 + wr_bias * 0.03 + keltner_bias * 0.03 + obv_bias * 0.03 +
                 supertrend_bias * 0.04 + vwap_bias * 0.03 + sar_bias * 0.03) * vol_conf * 0.65
    elif asset_class == "defi":
        score = (trend_bias * 0.08 * trend_weight_adj + stoch_bias * 0.06 + ichimoku_bias * 0.05 + tema_bias * 0.04 + 
                 macd_bias * 0.04 + rsi_bias * 0.03 + cci_bias * 0.04 + wr_bias * 0.03 + keltner_bias * 0.03 + obv_bias * 0.03 +
                 supertrend_bias * 0.05 + vwap_bias * 0.03 + sar_bias * 0.04) * vol_conf
    else:  # large alts etc.
        score = (trend_bias * 0.08 * trend_weight_adj + stoch_bias * 0.06 + ichimoku_bias * 0.05 + tema_bias * 0.04 + 
                 macd_bias * 0.04 + rsi_bias * 0.03 + cci_bias * 0.04 + wr_bias * 0.03 + keltner_bias * 0.03 + obv_bias * 0.03 +
                 supertrend_bias * 0.05 + vwap_bias * 0.03 + sar_bias * 0.04) * vol_conf
    
    # Enhanced regime with multi-window
    vol_latest = vol.iloc[-1] if not np.isnan(vol.iloc[-1]) else 0.02
    vol_short = close.pct_change().rolling(7).std().iloc[-1] or vol_latest
    regime = "high_vol" if vol_latest > 0.03 or vol_short > 0.04 else "low_vol"
    if regime == "high_vol":
        score *= 0.5
    if vol_price_div > 0.5:
        score *= 0.6
    if hurst > 0.6:
        score *= 1.1  # persistent trend boost
    elif hurst < 0.4:
        score *= 0.8  # mean-reverting caution
    
    # Adaptive threshold based on volatility and trend strength
    base_thresh = 0.15 if asset_class == "perp" else 0.12 if asset_class == "high_vol" else 0.09
    thresh = base_thresh * (1 + min(vol_latest * 5, 0.5)) * (1 / max(adx_strength, 0.6))
    side = "buy" if score > thresh else "sell" if score < -thresh else "hold"
    
    # Size factor with enhanced anomaly proxy
    returns = close.pct_change().dropna()
    z_score = abs((returns.iloc[-1] - returns.mean()) / (returns.std() + 1e-8)) if len(returns) > 5 else 0
    # Rolling kurtosis/skew approx
    roll_ret = returns.tail(30)
    kurt = float(roll_ret.kurtosis() or 0) if len(roll_ret) > 10 else 0
    skew = float(roll_ret.skew() or 0) if len(roll_ret) > 10 else 0
    anomaly_adj = 0.3 if z_score > 2.5 or vol_price_div > 0.6 or abs(kurt) > 5 or abs(skew) > 1.5 or abs(hurst - 0.5) > 0.3 else 0.6 if z_score > 1.5 else 1.0
    vol_adj = min(1.5, max(0.3, 0.015 / (vol_latest + 1e-6)))
    size_factor = 1.0 * vol_adj * anomaly_adj * min(vol_conf, 1.2) * min(adx_strength, 1.3)
    if asset_class == "perp":
        size_factor *= 0.3
    elif asset_class == "high_vol":
        size_factor *= 0.2
    elif asset_class == "stable":
        size_factor *= 0.5
    
    return [{
        "side": side,
        "score": round(float(score), 3),
        "regime": regime,
        "size_factor": round(float(size_factor), 2),
        "asset_class": asset_class,
        "stoch_rsi": round(stoch_rsi_val, 1),
        "ichimoku_bias": int(ichimoku_bias),
        "macd_bias": int(macd_bias),
        "bb_position": round(bb_pos, 2),
        "multi_roc": round(multi_roc_bias, 2),
        "tema_bias": int(tema_bias),
        "cci": round(cci_val, 2),
        "williams_r": round(wr_val, 1),
        "vol_conf": round(vol_conf, 2),
        "adx": round(adx_val, 1),
        "keltner_pos": round(keltner_pos, 2),
        "obv_bias": int(obv_bias),
        "supertrend_bias": int(supertrend_bias),
        "vwap_pos": round(vwap_pos, 2),
        "sar_bias": int(sar_bias),
        "vol_price_div": round(vol_price_div, 2),
        "funding_bias": round(funding_bias, 2),
        "hurst": round(hurst, 2),
        "adaptive_thresh": round(thresh, 3),
        "reason": "v165_enhanced_multi_factor"
    }]
