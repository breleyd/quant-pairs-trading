"""
Pair screening via cointegration testing.

Two price series are cointegrated if a linear combination of them is
stationary, even though each series individually is not (each behaves
like a random walk on its own). That stationary combination — the spread
— is what mean-reverts, and mean reversion is the entire basis of a
pairs-trading edge. Two stocks merely being *correlated* is not enough;
correlation can vanish, cointegration is the stronger, more durable claim.

Method: Engle-Granger two-step.
  1. Regress price_A on price_B (OLS) to get the hedge ratio (beta).
  2. Test the residual (the spread) for stationarity via ADF.
A low p-value on that ADF test is evidence the spread is stationary —
i.e. the pair is a real candidate, not spurious.
"""
import itertools
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
import statsmodels.api as sm


def hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> float:
    """OLS hedge ratio: price_a = beta * price_b + const."""
    model = sm.OLS(price_a, sm.add_constant(price_b)).fit()
    return model.params.iloc[1]


def spread(price_a: pd.Series, price_b: pd.Series, beta: float = None) -> pd.Series:
    """The (approximately) stationary combination, if the pair is cointegrated."""
    if beta is None:
        beta = hedge_ratio(price_a, price_b)
    return price_a - beta * price_b


def half_life(spread_series: pd.Series) -> float:
    """
    OU-process half-life of mean reversion, in trading days.

    Fit via OLS: delta(spread_t) = theta * (mu - spread_{t-1}) + noise,
    i.e. regress delta(spread) on lagged spread. The coefficient on the
    lagged term is -theta. Half-life = ln(2) / theta.

    A short half-life (fast reversion) is attractive but may not survive
    transaction costs. A very long one means capital sits idle. Deciding
    the acceptable range is one of your research calls — see screen_pairs.
    """
    s = spread_series.dropna()
    delta = (s - s.shift(1)).dropna()
    s_lag = s.shift(1).dropna()
    s_lag = s_lag.loc[delta.index]

    model = sm.OLS(delta, sm.add_constant(s_lag)).fit()
    theta = -model.params.iloc[1]
    if theta <= 0:
        return np.inf  # no mean reversion detected at all
    return np.log(2) / theta


def screen_pairs(prices: pd.DataFrame, significance: float = 0.05) -> pd.DataFrame:
    """
    Test every pair of columns in `prices` for cointegration.

    Returns a DataFrame ranked by ADF p-value (lower = stronger evidence),
    with each pair's hedge ratio and OU half-life alongside.

    TODO (yours): coint_pvalue < 0.05 alone is not a sufficient trading
    filter — with enough pairs tested, some will look "significant" by
    chance (multiple-testing). Decide what else should gate a pair as
    genuinely tradeable: a sane half-life range, same-sector economic
    rationale, minimum history, out-of-sample re-confirmation, etc.
    This decision is genuinely part of the research, not a formality.
    """
    results = []
    tickers = prices.columns.tolist()

    for a, b in itertools.combinations(tickers, 2):
        pa, pb = prices[a].dropna(), prices[b].dropna()
        common = pa.index.intersection(pb.index)
        if len(common) < 250:  # need at least ~1 trading year of overlap
            continue
        pa, pb = pa.loc[common], pb.loc[common]

        _, pvalue, _ = coint(pa, pb)
        beta = hedge_ratio(pa, pb)
        s = spread(pa, pb, beta)
        hl = half_life(s)

        results.append({
            "asset_a": a,
            "asset_b": b,
            "coint_pvalue": pvalue,
            "hedge_ratio": beta,
            "half_life_days": hl,
        })

    df = pd.DataFrame(results).sort_values("coint_pvalue").reset_index(drop=True)
    df["significant"] = df["coint_pvalue"] < significance
    return df
