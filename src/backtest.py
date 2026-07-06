"""
Vectorized backtest engine for a pairs-trading spread strategy.

READ THIS FILE CAREFULLY — it's the one piece of this repo built to be
studied, not extended. The rest of the pipeline has TODOs for you to
fill in with real research; this file demonstrates infrastructure that
needs to be correct, not tuned.

THE SINGLE MOST IMPORTANT LINE BELOW is the .shift(1) on positions.
A signal computed using bar t's closing price cannot be ACTED ON until
bar t+1 — you don't know today's close until the market has closed.
Forgetting this shift is the single most common way a backtest lies to
you: it lets the strategy trade on information it would not have had
in real time, and the resulting Sharpe ratio is fiction. This is worth
internalizing early — it's the first thing an experienced quant will
check when you walk them through a backtest.
"""
import pandas as pd


def run_backtest(
    price_a: pd.Series,
    price_b: pd.Series,
    signals: pd.DataFrame,
    hedge_ratio: float,
    cost_bps: float = 5.0,
    capital: float = 100_000.0,
) -> pd.DataFrame:
    """
    signals   : output of generate_signals() — must contain a 'position' column
    cost_bps  : round-trip transaction cost in basis points, charged on
                every CHANGE in position (both legs move together here)

    Returns a DataFrame with per-bar returns and the resulting equity curve.
    """
    df = pd.DataFrame(index=signals.index)
    df["price_a"] = price_a
    df["price_b"] = price_b

    # --- the anti-lookahead shift ---
    # A position decided using bar t's data can only be entered at bar t+1.
    df["position"] = signals["position"].shift(1).fillna(0)

    # Spread return, roughly dollar-neutral: long/short the two legs in
    # the hedge_ratio proportion.
    ret_a = df["price_a"].pct_change()
    ret_b = df["price_b"].pct_change()
    spread_return = ret_a - hedge_ratio * ret_b

    df["strategy_return"] = df["position"] * spread_return

    # Transaction costs: charged whenever the position changes at all
    # (opening OR closing). This is a simplification — TODO (yours):
    # real cost also depends on trade size, liquidity, and — for the
    # short leg specifically — borrow availability and cost, which this
    # model ignores entirely. Worth naming as a limitation, not hiding it.
    position_change = df["position"].diff().abs().fillna(0)
    df["cost"] = position_change * (cost_bps / 10_000)
    df["strategy_return_net"] = df["strategy_return"] - df["cost"]

    df["equity"] = capital * (1 + df["strategy_return_net"].fillna(0)).cumprod()

    return df
