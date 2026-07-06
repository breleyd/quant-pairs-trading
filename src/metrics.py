"""
Standard performance metrics for evaluating a backtest's equity curve.
"""
import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    r = returns.dropna()
    if len(r) == 0 or r.std() == 0:
        return 0.0
    return (r.mean() / r.std()) * np.sqrt(periods_per_year)


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return drawdown.min()


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    equity = equity.dropna()
    n_periods = len(equity)
    if n_periods == 0 or equity.iloc[0] <= 0:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0]
    years = n_periods / periods_per_year
    if years <= 0 or total_return <= 0:
        return 0.0
    return total_return ** (1 / years) - 1


def win_rate(returns: pd.Series) -> float:
    r = returns.dropna()
    active = r[r != 0]
    if len(active) == 0:
        return 0.0
    return (active > 0).mean()


def summary(returns: pd.Series, equity: pd.Series) -> dict:
    return {
        "Sharpe": round(sharpe_ratio(returns), 2),
        "CAGR": f"{cagr(equity):.1%}",
        "Max Drawdown": f"{max_drawdown(equity):.1%}",
        "Win Rate": f"{win_rate(returns):.1%}",
    }
