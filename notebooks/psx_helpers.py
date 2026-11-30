# Shared functions used by every notebook, so the same code always produces the same numbers.
# Sections: cleaning the raw prices, price/technical features, macro-side features, the prediction target.

import pandas as pd
import numpy as np
from pathlib import Path



# Converts volume text such as '157.34M' into a number (157,340,000). An unexpected unit raises an error
# instead of being guessed, so a changed export format is noticed.
def parse_volume(x):

    multiplier_dict = {'K': 1000, 'M':1000000, 'B':1000000000}
    
    # Missing volume stays missing.
    if pd.isna(x):
        return np.nan
    
    # Split the text into the number part ('157.34') and the unit letter ('M').
    x_1 = x[:-1]
    x_2 = x[-1]

    # Strict on purpose: an unknown unit is an error, not a guess.
    if x_2 not in multiplier_dict:
        raise ValueError(f"The last digit of this volume may be a number, pls check {x!r}")
    
    # Number x size of the unit (K = thousand, M = million, B = billion).
    multiplier = multiplier_dict[x_2]
    return float(x_1) * multiplier



# RSI (Relative Strength Index, 0-100): compares the average size of recent up days with recent down days
# over `window` days. High (above ~70) = strong recent buying, low (below ~30) = strong recent selling.
# Simple-average version (not Wilder smoothing).
def calculate_rsi(close_prices, window=14):
    """
    Computes RSI over a rolling window.
    close_prices: a pandas Series of closing prices, indexed by date.
    """
    delta = close_prices.diff()  # day-over-day price change

    # Split each day's change into its gain part and its loss part (both as positive numbers).
    gains = delta.clip(lower = 0)
    losses = delta.clip(upper = 0).abs()

    # Average gain and average loss over the window.
    avg_gain = gains.rolling(window).mean()
    avg_loss = losses.rolling(window).mean()

    # RS = average gain / average loss; the RSI formula turns it into a 0-100 scale.
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi



# MACD (Moving Average Convergence Divergence): trend / momentum indicator.
# macd_line = fast EMA - slow EMA; signal_line = smoothed macd_line; histogram = macd_line - signal_line.
# EMA = moving average that weights recent days more. The first ~26 rows are unreliable (the averages
# start from a single price).
def calculate_macd(close_prices, fast=12, slow=26, signal=9):
    """
    Computes MACD line, signal line, and histogram.
    close_prices: a pandas Series of closing prices, indexed by date.
    """
    ema_fast = close_prices.ewm(span = fast, adjust = False).mean()
    ema_slow = close_prices.ewm(span = slow, adjust = False).mean()

    macd_line = ema_fast - ema_slow

    signal_line = macd_line.ewm(span = signal, adjust = False).mean()

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram



# Features built only from the KSE-100's own closing prices (all look backward only): returns over
# 1/5/10/20 trading days, distance from the 20- and 50-day moving averages, and volatility.
def price_features(df):
    """
    df: DataFrame with at least a 'close' column, indexed by date.
    Returns a new DataFrame of engineered features (same index as df).
    """
    features = pd.DataFrame(index=df.index)

    features['return_1d'] = df['close'].pct_change(1)
    features['return_5d'] = df['close'].pct_change(5)
    features['return_10d'] = df['close'].pct_change(10)
    features['return_20d'] = df['close'].pct_change(20)

    # Moving averages: the average close over the last 20 / 50 trading days.
    ma_20 = df['close'].rolling(20).mean()
    ma_50 = df['close'].rolling(50).mean()

    # How far today's close is above/below each moving average, as a fraction
    # (so the value does not depend on the level of the index).
    features['price_vs_ma20'] = (df['close'] - ma_20) / ma_20
    features['price_vs_ma50'] = (df['close'] - ma_50) / ma_50

    features['ma20_vs_ma50'] = (ma_20 - ma_50) / ma_50

    # Volatility = how much the daily returns fluctuate over the last 10 / 20 days.
    features['volatility_10d'] = features['return_1d'].rolling(10).std()
    features['volatility_20d'] = features['return_1d'].rolling(20).std()

    return features



# Flags a possible 'profit-booking' moment (traders selling after a quick rally).
# z-score = the 5-day return divided by its recent typical size. The flag is 1 when the 20-day z-score is above
# `z_threshold` AND at least `min_up_days` of the last 5 days were up days. NaN until the inputs exist.
def profit_booking_signal(df, features, z_threshold=1.5, min_up_days=3):
    """
    df: original OHLCV DataFrame
    features: output of price_features() -- needs return_5d, return_1d

    Builds z-scores against BOTH 10-day and 20-day rolling volatility of return_5d,
    rather than picking one upfront. Which window predicts better is an empirical
    question for later (Phase 6 feature importance), not something to assume now.
    """
    signal = pd.DataFrame(index=df.index)

    return_5d_vol_10d = features['return_5d'].rolling(10).std()
    return_5d_vol_20d = features['return_5d'].rolling(20).std()

    signal['return_5d_zscore_10d'] = features['return_5d'] / return_5d_vol_10d
    signal['return_5d_zscore_20d'] = features['return_5d'] / return_5d_vol_20d

    # 1 for each up day. 'consecutive_ups_5d' counts HOW MANY of the last 5 days were up (not an unbroken streak).
    up_day = (features['return_1d'] > 0).astype(int)
    signal['consecutive_ups_5d'] = up_day.rolling(5).sum()

    # The flag: unusually strong 5-day move AND enough up days.
    signal['profit_booking_risk'] = (
        (signal['return_5d_zscore_20d'] > z_threshold) &
        (signal['consecutive_ups_5d'] >= min_up_days)
    ).astype(int)

    # Where the inputs do not exist yet, the flag must be NaN, not 0
    # (a comparison with NaN is False, which would wrongly look like 'no rally').
    signal['profit_booking_risk'] = signal['profit_booking_risk'].where(signal['return_5d_zscore_20d'].notna() & signal['consecutive_ups_5d'].notna())

    return signal



# volume_ratio = today's volume / its 20-day average (above 1 = unusually busy).
# hl_range = (high - low) / close, the day's trading range as a fraction of the close.
def volume_hl_features(df):
    """
    df: OHLCV DataFrame with 'volume', 'high', 'low', 'close' columns.
    NOTE: volume is ~100% missing 2019-2024 in this dataset (checked directly
    against the raw source -- genuine gap, not a parsing issue). volume_ratio
    will be NaN for that whole window, by design.
    """
    features = pd.DataFrame(index=df.index)

    # NaN wherever the 20-day window contains missing volume (the 2019-2024 gap).
    features['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()

    features['hl_range'] = (df['high'] - df['low']) / df['close']

    return features



# Describes the interest-rate 'regime' on every calendar day:
# - rate_direction: direction of the LAST change (-1 cut, +1 hike), carried forward
# - days_since_rate_change: days since that change
# - policy_rate_chg_365d: net change in the policy rate over the last 365 days
# (A plain one-day 'change' flag would be 0 on about 99% of days, which is why the regime is carried forward.)
def regime_flags(macro):
    """macro: macro_daily DataFrame (calendar-daily index) with 'policy_rate'."""
    regime = pd.DataFrame(index=macro.index)
    # Day-over-day change in the policy rate (non-zero only on days the rate changed).
    change = macro['policy_rate'].diff()

    # Direction of each change (-1, 0, +1). Zeros (no change) become NaN so the forward-fill carries the last real direction.
    regime['rate_direction'] = np.sign(change)
    regime['rate_direction'] = regime['rate_direction'].replace(0, np.nan)
    regime['rate_direction'] = regime['rate_direction'].ffill()

    # The date of each rate change, carried forward to every following day.
    change_dates = pd.Series(regime.index, index=regime.index).where(change.fillna(0) != 0)
    change_dates = change_dates.ffill()
    # Days between today and the last change.
    regime['days_since_rate_change'] = (regime.index - change_dates).dt.days

    # Policy rate today minus the policy rate 365 days ago.
    regime['policy_rate_chg_365d'] = macro['policy_rate'] - macro['policy_rate'].shift(365)

    return regime



# Month (1-12) and weekday (0 = Monday ... 4 = Friday) of each trading day, so the model can pick up any
# seasonal or day-of-week pattern. Known in advance, so no lookahead.
def calendar_features(df):
    """df: DataFrame indexed by trading date."""
    features = pd.DataFrame(index=df.index)

    features['month'] = features.index.month

    features['day_of_week'] = features.index.dayofweek

    return features



# Oil return over the last 7 and 28 CALENDAR days (percent change). Returns, not price levels, because oil prices
# trend over the years. fill_method=None: missing days stay missing instead of being silently filled.
def oil_features(macro):
    """macro: macro_daily DataFrame (calendar-daily index) with 'oil_brent'."""
    oil = pd.DataFrame(index=macro.index)

    oil['oil_ret_7d'] = macro['oil_brent'].pct_change(7, fill_method = None)

    oil['oil_ret_28d'] = macro['oil_brent'].pct_change(28, fill_method = None)

    return oil



# Counts how many of 3 stress signs are present (0-3): the rupee fell more than 5% in 20 days; inflation is above
# the policy rate (negative real rate); KIBOR is more than 1 point above the policy rate.
# Thresholds are fixed round numbers, never fitted. NaN if any input is missing.
def stress_score(macro, pkr_threshold=0.05, real_rate_threshold=0.0, spread_threshold=1.0):
    """macro: macro_daily DataFrame (calendar-daily index)."""
    stress = pd.DataFrame(index=macro.index)

    # One True/False question per day for each stress sign.
    currency = macro['pkr_usd_chg_20d'] > pkr_threshold
    real_neg = macro['real_rate'] < real_rate_threshold
    spread_wide = macro['kibor_spread'] > spread_threshold

    # Add them up (True counts as 1).
    stress['stress_score'] = currency.astype(int) + real_neg.astype(int) + spread_wide.astype(int)

    # Missing inputs must give NaN, not 0 (a comparison with NaN is False, which would look like 'no stress').
    stress['stress_score'] = stress['stress_score'].where(macro['pkr_usd_chg_20d'].notna() & macro['real_rate'].notna() & macro['kibor_spread'].notna())

    return stress



# 1 on days when the policy rate has not changed for at least `min_hold_days` AND the real rate is negative
# (inflation above the rate): the central bank sits still while inflation runs ahead. 0 otherwise;
# NaN if either input is missing.
def hold_flag(macro, regime, min_hold_days=90, real_rate_threshold=0.0):
    """macro: macro_daily; regime: output of regime_flags (has days_since_rate_change)."""
    hold = pd.DataFrame(index=macro.index)

    # True/False: has the rate been on hold for a long time? True/False: is the real rate negative?
    long_hold = regime['days_since_rate_change'] >= min_hold_days
    behind = macro['real_rate'] < real_rate_threshold

    # Both conditions at once (&), as 0/1.
    hold['held_behind_inflation'] = (long_hold & behind).astype(int)

    # NaN where either input is unknown.
    hold['held_behind_inflation'] = hold['held_behind_inflation'].where(regime['days_since_rate_change'].notna() & macro['real_rate'].notna())

    return hold



# Turns the raw KSE-100 export (all text, e.g. '32,503.80' and '157.34M') into clean numbers: the price
# columns become floats, volume goes through parse_volume, and the unused 'change %' column is dropped.
# Works on a copy, so the original table is left untouched.
def clean_kse100(df):
    """df: KSE-100 table as read from the raw export (text columns). Returns a new, clean numeric DataFrame."""
    new = df.copy() 
    # Remove the thousands separators and convert to float.
    for col in ['close', 'open', 'high', 'low']:
        new[col] = new[col].astype(str).str.replace(',', '').astype(float)
    # '157.34M' -> 157340000.0
    new['volume'] = new['volume'].apply(parse_volume)
    # 'change %' is not used by any feature.
    new = new.drop(columns = 'change %')
    
    return new



# The label we predict: 1 if the close 7 CALENDAR days later (or the last trading close before that day, if it
# falls on a weekend or holiday) is higher than today's close, else 0. The last days, whose future is unknown, are NaN.
def create_target(close, horizon_days=7):
    """
    close: Series of KSE-100 closes indexed by TRADING date.
    Label = 1 if the last trading close on or before (t + horizon_days calendar days) is greater than close(t); else 0.
    Rows whose horizon extends past the last date -> NaN.
    """
    # Calendar-daily closes: weekends and holidays carry the last trading close forward.
    cal = close.resample('D').last().ffill()
    # Look `horizon_days` ahead on the calendar series (a negative shift pulls the future into today's row).
    future_close = cal.shift(-horizon_days)
    # Compare with today's close, keep the trading days only, and set NaN where the future is unknown
    # (so the last days are NaN, not a false 0).
    target = ((future_close > cal).astype(int).reindex(close.index)).where(future_close.notna())
    return target



# Energy and fertiliser price features (8 columns), built from the AskAnalyst series in macro_daily:
# - % change over 365 calendar days: gas (UCPI), electricity, fertilisers, coal (monthly WPI/UCPI indices)
# - % change over 90 calendar days: furnace oil (monthly), urea and LPG (weekly item prices)
# - days since the last change in the gas charges index (gas moves in steps)
# Changes, not price levels, because the levels trend (a level could act as a clock).
# All monthly indices were REBASED in July 2019 (first publish day = new_base_start): a % change whose window starts
# before that day would compare two different bases, so those values are blanked. The weekly item prices have no
# base, so they need no blanking. They start late (365-day monthly ones ~2020-07-31), so a model that needs all
# of them can only train from mid-2020: judge them by ablation on a common window.
def energy_features(macro, new_base_start):
    """
    macro: macro_daily DataFrame (calendar-daily index, one row per day) with gas_ucpi, elec_wpi, fert_wpi, coal_wpi,
           furnace_wpi, urea_spi and lpg_spi.
    new_base_start: first publish day of the new base of the monthly indices (2019-08-01), a Timestamp.
    Returns a DataFrame with the same index. Unlagged: notebook 02 adds the one-day join lag.
    """
    energy = pd.DataFrame(index=macro.index)

    # Percent change over N calendar days (one row = one day). fill_method=None: a missing value stays missing
    # instead of being silently filled.
    energy['gas_ucpi_chg_365d'] = macro['gas_ucpi'].pct_change(365, fill_method = None)
    energy['elec_wpi_chg_365d'] = macro['elec_wpi'].pct_change(365, fill_method = None)
    energy['fert_wpi_chg_365d'] = macro['fert_wpi'].pct_change(365, fill_method = None)
    energy['coal_wpi_chg_365d'] = macro['coal_wpi'].pct_change(365, fill_method = None)
    energy['furnace_wpi_chg_90d'] = macro['furnace_wpi'].pct_change(90, fill_method = None)
    energy['urea_spi_chg_90d'] = macro['urea_spi'].pct_change(90, fill_method = None)
    energy['lpg_spi_chg_90d'] = macro['lpg_spi'].pct_change(90, fill_method = None)

    # Rebase rule (monthly series only): blank every day whose N-day window starts before the new base,
    # i.e. while the date is earlier than new_base_start + N days. .mask blanks where the condition is True.
    energy['gas_ucpi_chg_365d'] = energy['gas_ucpi_chg_365d'].mask(macro.index < new_base_start + pd.Timedelta(days=365))
    energy['elec_wpi_chg_365d'] = energy['elec_wpi_chg_365d'].mask(macro.index < new_base_start + pd.Timedelta(days=365))
    energy['fert_wpi_chg_365d'] = energy['fert_wpi_chg_365d'].mask(macro.index < new_base_start + pd.Timedelta(days=365))
    energy['coal_wpi_chg_365d'] = energy['coal_wpi_chg_365d'].mask(macro.index < new_base_start + pd.Timedelta(days=365))
    energy['furnace_wpi_chg_90d'] = energy['furnace_wpi_chg_90d'].mask(macro.index < new_base_start + pd.Timedelta(days=90))

    # Day-over-day change in the gas index (non-zero only on the day a new value is published).
    change = macro['gas_ucpi'].diff()
    # The date of each gas change, carried forward to every following day.
    change_dates = pd.Series(macro.index, index=macro.index).where(change.fillna(0) != 0)
    change_dates = change_dates.ffill()
    # Days between today and the last gas change.
    # NOTE: the step on 2019-08-01 is the rebase (292.9 -> 216.9; it may also be a real tariff change: unknown),
    # so this counter restarts there. Counted as a change for now (undecided).
    energy['gas_ucpi_days_since_change'] = (macro.index - change_dates).dt.days

    # Blank where the gas index itself is missing (after its 62-day cap), so the counter does not keep running.
    energy['gas_ucpi_days_since_change'] = energy['gas_ucpi_days_since_change'].where(macro['gas_ucpi'].notna())

    return energy
