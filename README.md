# Statistical Arbitrage — Pairs Trading Research Pipeline

A from-scratch pairs-trading research pipeline: screen a universe for
cointegrated pairs, generate mean-reversion signals, backtest with
realistic costs and **zero lookahead bias**, validate out-of-sample, and
write it up as an honest research note.

This is a **starter scaffold**, not a finished strategy. The engineering
(data pipeline, the anti-lookahead backtest engine, metrics) is built and
tested. The research — which pairs, which thresholds, whether the edge
survives out-of-sample, what it all means — is deliberately left for you
to do. That's the actual point of the project.

## Why this project

Pairs trading sits on exactly the statistical foundation this is meant to
exercise: cointegration, OLS, stationarity, and mean-reversion dynamics
(Ornstein-Uhlenbeck). It also forces the single hardest habit in
quantitative research — treating your own backtest with suspicion until
you've actively tried to break it.

## Project structure

```
quant-pairs-trading/
├── README.md
├── requirements.txt
├── run_example.py          # end-to-end demo — run this first
├── src/
│   ├── data.py              # yfinance fetch + caching
│   ├── cointegration.py     # Engle-Granger pair screening + OU half-life
│   ├── signals.py           # rolling z-score -> position
│   ├── backtest.py          # THE FILE TO READ CAREFULLY — anti-lookahead engine
│   └── metrics.py           # Sharpe, drawdown, CAGR, win rate
├── tests/
│   └── test_pipeline.py     # verified against synthetic OU data — all passing
└── data/cache/               # downloaded prices cache here
```

## Setup

```bash
pip install -r requirements.txt
pytest tests/ -v          # confirms the pipeline logic is correct — no network needed
python run_example.py     # the real thing — needs internet for yfinance
```

The test suite runs on synthetic, simulated cointegrated data specifically
so you can verify the *engineering* is correct independent of whatever
market data you have access to. All 5 tests pass as shipped.

## The 8-week plan

- [ ] **Week 1 — Setup & warm-up.** Get the repo running. Before touching
  the real pipeline, build a *throwaway* toy momentum backtest and
  deliberately introduce a lookahead bug (compute the signal and apply it
  on the same bar), watch the Sharpe look absurdly good, then fix it and
  watch it collapse to something realistic. Do this once, by hand — it's
  the fastest way to make `backtest.py`'s `.shift(1)` visceral rather than
  something you just take on faith.
- [ ] **Week 2 — Cointegration.** Run `screen_pairs()` across a real
  universe (the starter list in `data.py`, or your own). Get comfortable
  with what the Engle-Granger p-value and half-life actually mean. Pick
  2–3 candidates you can defend, not just the lowest p-value.
- [ ] **Week 3 — Signal generation.** Tune the z-score window and
  thresholds in `signals.py` — and be able to justify the numbers against
  the pair's own half-life and z-score distribution, not just convention.
- [ ] **Week 4 — Backtest & bias audit.** Run the full backtest on your
  chosen pair(s). Actively audit for lookahead and survivorship bias
  (is your universe free of delisted/failed companies?). Sanity-check the
  transaction cost assumption against realistic bid-ask spreads.
- [ ] **Week 5 — Performance evaluation.** Compute the full metrics suite.
  Compare against buy-and-hold. Then compute a deliberately "cheating"
  in-sample-only version and watch the gap — that gap *is* overfitting,
  made visible rather than theoretical.
- [ ] **Week 6 — Walk-forward validation.** Split into rolling train/test
  windows. Test how sensitive your results are to the exact threshold
  choices. This is where most backtests quietly die, and that's the
  correct outcome to be prepared for, not a failure of the project.
- [ ] **Week 7 — Scale to a multi-pair portfolio.** Run the pipeline
  across several screened pairs, not just one. If the edge only exists on
  your original pair, that's evidence it may have been luck.
- [ ] **Week 8 — Research note + polish.** Write it up: hypothesis,
  method, results, and an honest limitations section. Clean the repo,
  finish the README, push the final version. *This write-up is the actual
  interview artifact* — "walk me through a project" is answered by this
  document, not by the code.

## Known limitations (name these yourself before anyone else does)

- No modeling of short-borrow availability or cost — real stat-arb desks
  live or die on this and it's entirely absent here.
- Transaction costs are a flat basis-point assumption, not a function of
  trade size or liquidity.
- No explicit survivorship-bias control on the universe — worth checking
  what `STARTER_UNIVERSE` would have looked like point-in-time historically.
- Ignores dividends/corporate actions beyond what `auto_adjust=True`
  handles automatically in yfinance.

Naming these upfront, unprompted, in your research note is itself a
signal of quant research maturity — it's exactly what separates a
polished toy from work that reads as genuinely careful.

## Not investment advice

Educational project. Nothing here is a recommendation to trade anything.
