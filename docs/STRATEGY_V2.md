# Strategy v2: rules fixed before scoring

Written and committed on 29 Nov 2026, **before** any v2 result on the test window (1 Jul 2025 → 6 Nov 2026) was computed.
The v1 test results (agents: win rate 40.4%, Sharpe −1.47) were already known; v2 is chosen only from data before the
test window, so it can be judged fairly. Whatever v2 scores on the test window is reported as it comes out, next to v1, and no rule is changed afterwards.

## Evidence used (no test-window data)

History 2016–2023, every setup found by `src/features/setups.py`, 5-day labels (entry at the open):

| Setup | Market regime | n | Share up after 5 days |
|---|---|---|---|
| breakout | all | 1,684 | 48.4% |
| momentum | all | 9,944 | 50.7% |
| pullback_uptrend | VIX not high / high | 3,685 / 1,655 | 53.4% / 49.6% |
| oversold_bounce | Nifty above / below 200-day EMA | 397 / 249 | 58.4% / 49.0% |

Exit geometry on a 4,000-setup sample of the same history (5-day hold, net of ~0.25% round-trip costs):

| Stop × ATR | Target × ATR | Win rate | Mean net return | Profit factor |
|---|---|---|---|---|
| 1.5 | 3.0 (v1) | 47.0% | −0.09% | 0.94 |
| 2.0 | 1.5 (v2) | 51.2% | −0.06% | 0.96 |

Calibration window (1 Feb – 30 Jun 2025, agent plans): breakout plans went up 33% of the time (n = 15); the
agents' confidence did not rank outcomes, so it is not used as a filter.

## Rules (applied in code to signals, after the agents and before the backtest)

1. **Exit geometry:** stop = 2.0 × ATR14 (clipped to 1–8% of entry), target = 1.5 × ATR14. Holding period unchanged
   (the plan's `holding_days` for the agents, 5 days for the baselines). This trades a smaller payoff per win for a higher
   win rate; the Critic's minimum reward-to-risk check applies to the agents' own plan, not to this execution rule.
2. **No breakouts:** drop `breakout` setups.
3. **Oversold bounces only in an uptrend:** keep `oversold_bounce` only when the Nifty 50 is above its 200-day EMA
   (`nifty_ema200_gap > 0`, known at 08:30 IST).
4. **No pullbacks in high volatility:** drop `pullback_uptrend` when India VIX is in the top tercile, with the tercile
   cut-points fitted on 2016–2022 (`regime.vix_band_period`).
5. Everything else as v1: long only, Critic-accepted plans only, same portfolio sizing, costs and Exit Monitor.

The same rules 1–4 apply to the price-only baseline `setups_top3` (v2 version), so the comparison stays like for like.

## What is reported

Test window, v1 and v2 side by side, for the agents and `setups_top3`: number of trades, win rate with its 95% block-bootstrap
interval, profit factor, Sharpe, max drawdown, total return. The target is a win rate above 50%. If v2 falls short, or wins
more often but loses money, the report says so.
