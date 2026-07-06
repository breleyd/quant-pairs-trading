"""
Sanity tests using synthetic cointegrated data (a simulated
Ornstein-Uhlenbeck spread), so the pipeline can be verified without
network access. Run with: pytest tests/test_pipeline.py -v

These are infrastructure tests — they confirm the pipeline is wired up
correctly. They do NOT tell you whether any real-world pair has a
tradeable edge; that's a separate, harder question you'll answer with
real data in Weeks 2-7.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.cointegration import hedge_ratio, spread, half_life, screen_pairs
from src.signals import generate_signals
from src.backtest import run_backtest
from src.metrics import summary


def simulate_cointegrated_pair(n=1000, beta=1.5, theta=0.05, seed=42):
    """
    Simulate two series where B is a random walk and the spread
    (A - beta*B) follows a mean-reverting OU process. A is reconstructed
    as beta*B + spread, so A and B are cointegrated by construction —
    this gives us ground truth to test the pipeline against.
    """
    rng = np.random.default_rng(seed)
    b_returns = rng.normal(0, 0.01, n)
    price_b = 100 * np.exp(np.cumsum(b_returns))

    ou = np.zeros(n)
    mu, sigma = 0.0, 0.5
    for t in range(1, n):
        ou[t] = ou[t - 1] + theta * (mu - ou[t - 1]) + rng.normal(0, sigma)

    price_a = beta * price_b + ou + 50  # offset keeps A comfortably positive
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return (
        pd.Series(price_a, index=idx, name="A"),
        pd.Series(price_b, index=idx, name="B"),
    )


def test_hedge_ratio_recovers_beta():
    a, b = simulate_cointegrated_pair(beta=1.5)
    beta_hat = hedge_ratio(a, b)
    assert abs(beta_hat - 1.5) < 0.1, f"expected ~1.5, got {beta_hat}"


def test_half_life_is_finite_and_positive():
    a, b = simulate_cointegrated_pair()
    s = spread(a, b)
    hl = half_life(s)
    assert 0 < hl < 500, f"unexpected half-life: {hl}"


def test_screen_pairs_flags_the_synthetic_pair():
    a, b = simulate_cointegrated_pair()
    prices = pd.DataFrame({"A": a, "B": b})
    result = screen_pairs(prices)
    assert result.iloc[0]["coint_pvalue"] < 0.05, "should detect the constructed pair"


def test_backtest_shifts_positions_forward():
    """The core anti-lookahead check: the position ACTUALLY HELD at bar t
    must equal the raw signal from bar t-1, never bar t itself."""
    a, b = simulate_cointegrated_pair()
    s = spread(a, b)
    sig = generate_signals(s)
    result = run_backtest(a, b, sig, hedge_ratio=hedge_ratio(a, b))

    expected = sig["position"].shift(1).fillna(0)
    pd.testing.assert_series_equal(result["position"], expected, check_names=False)


def test_full_pipeline_runs_end_to_end():
    a, b = simulate_cointegrated_pair(theta=0.08)  # faster reversion
    beta = hedge_ratio(a, b)
    s = spread(a, b, beta)
    sig = generate_signals(s, window=30, entry_z=1.5, exit_z=0.5)
    result = run_backtest(a, b, sig, hedge_ratio=beta)
    stats = summary(result["strategy_return_net"], result["equity"])

    print("\nSynthetic pipeline test —", stats)
    assert "Sharpe" in stats
    assert np.isfinite(result["equity"].iloc[-1])
    assert result["equity"].iloc[-1] > 0


if __name__ == "__main__":
    test_hedge_ratio_recovers_beta()
    test_half_life_is_finite_and_positive()
    test_screen_pairs_flags_the_synthetic_pair()
    test_backtest_shifts_positions_forward()
    test_full_pipeline_runs_end_to_end()
    print("\nAll sanity checks passed.")
