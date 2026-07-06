"""
Signal generation: turn a spread into a long/short/flat position via a
rolling z-score.

The thresholds below are placeholders, deliberately. Tuning and — more
importantly — JUSTIFYING them against the pair's own z-score distribution
and half-life (not just convention) is real research work, not a
formality to skip.
"""
import pandas as pd


def zscore(series: pd.Series, window: int) -> pd.Series:
    roll_mean = series.rolling(window).mean()
    roll_std = series.rolling(window).std()
    return (series - roll_mean) / roll_std


def generate_signals(
    spread_series: pd.Series,
    window: int = 30,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 4.0,
) -> pd.DataFrame:
    """
    Rules:
      - Long the spread  when z < -entry_z  (spread abnormally LOW  -> bet it rises)
      - Short the spread when z >  entry_z  (spread abnormally HIGH -> bet it falls)
      - Exit               when |z| < exit_z  (reverted back toward the mean)
      - Stop out            when |z| > stop_z  (reversion thesis has likely broken —
                                                 e.g. the cointegration relationship
                                                 itself may have structurally changed)

    TODO (yours): window/entry_z/exit_z/stop_z are placeholders. A pair
    with a 5-day half-life needs a different window than one with a
    60-day half-life — using the same defaults for both is a red flag
    an interviewer will probe.

    Returns a DataFrame with columns: zscore, position.
    `position` is the position implied by information available AT this
    bar — see backtest.py for why it still can't be acted on until the
    next bar.
    """
    z = zscore(spread_series, window)

    long_entry = z < -entry_z
    short_entry = z > entry_z
    exit_signal = z.abs() < exit_z
    stop_signal = z.abs() > stop_z

    pos = 0
    positions = []
    for i in range(len(z)):
        if pd.isna(z.iloc[i]):
            positions.append(0)
            continue
        if pos == 0:
            if long_entry.iloc[i]:
                pos = 1
            elif short_entry.iloc[i]:
                pos = -1
        else:
            if exit_signal.iloc[i] or stop_signal.iloc[i]:
                pos = 0
        positions.append(pos)

    position = pd.Series(positions, index=z.index)
    return pd.DataFrame({"zscore": z, "position": position})
