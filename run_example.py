"""
End-to-end example: fetch data -> screen for pairs -> pick the top
candidate -> generate signals -> backtest -> print + plot results.

Requires internet access (yfinance needs to reach Yahoo Finance), so
run this on your own machine, not in a restricted sandbox.

    python run_example.py

This is a STARTING POINT, not a finished strategy. Read the TODOs in
src/cointegration.py and src/signals.py — the choices flagged there are
the actual research this project is meant to teach you.
"""
import matplotlib.pyplot as plt

from src.data import fetch_prices, STARTER_UNIVERSE
from src.cointegration import hedge_ratio, spread, screen_pairs
from src.signals import generate_signals
from src.backtest import run_backtest
from src.metrics import summary


def main():
    print(f"Fetching {len(STARTER_UNIVERSE)} tickers...")
    prices = fetch_prices(STARTER_UNIVERSE, start="2018-01-01")
    print(f"Got {prices.shape[0]} trading days x {prices.shape[1]} tickers.\n")

    print("Screening all pairs for cointegration...")
    candidates = screen_pairs(prices)
    print(candidates.head(10).to_string(index=False))

    # TODO (yours): don't just grab #1 blindly — sanity-check it against
    # the half-life range and economic rationale, per the TODO in
    # cointegration.py, before treating it as your working pair.
    top = candidates.iloc[0]
    a, b = top["asset_a"], top["asset_b"]
    beta = top["hedge_ratio"]
    print(f"\nUsing top candidate: {a} / {b}  (hedge ratio {beta:.3f}, "
          f"half-life {top['half_life_days']:.1f} days)")

    pa, pb = prices[a], prices[b]
    s = spread(pa, pb, beta)

    # TODO (yours): these are placeholder thresholds — see signals.py
    sig = generate_signals(s, window=30, entry_z=2.0, exit_z=0.5, stop_z=4.0)

    result = run_backtest(pa, pb, sig, hedge_ratio=beta)
    stats = summary(result["strategy_return_net"], result["equity"])

    print("\n--- Backtest summary (in-sample, unvalidated) ---")
    for k, v in stats.items():
        print(f"{k:>14}: {v}")
    print("\nReminder: this is IN-SAMPLE. Week 6 is about finding out if")
    print("any of this survives out-of-sample. Don't trust it yet.")

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(pa.index, pa, label=a)
    axes[0].plot(pb.index, pb, label=b)
    axes[0].set_title(f"{a} vs {b} — price")
    axes[0].legend()

    axes[1].plot(sig.index, sig["zscore"])
    axes[1].axhline(2.0, color="red", linestyle="--", linewidth=0.8)
    axes[1].axhline(-2.0, color="red", linestyle="--", linewidth=0.8)
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_title("Spread z-score")

    axes[2].plot(result.index, result["equity"])
    axes[2].set_title("Equity curve (net of costs)")

    plt.tight_layout()
    plt.savefig("data/cache/example_output.png", dpi=120)
    print("\nSaved plot to data/cache/example_output.png")


if __name__ == "__main__":
    main()
