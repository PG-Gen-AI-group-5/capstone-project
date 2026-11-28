# Strategy v3 search: result "no v3" (not scored on the test window)

Run on 29 Nov 2026 with `python -m src.evaluation.search_v3`. The code refuses to read any data after 30 Jun 2025, so the
test window (1 Jul 2025 → 6 Nov 2026) was never touched.

## Goal and protocol (fixed before the search)

Goal: a rule that makes money after Indian trading costs with a win rate above 52%.

1. 96 candidate rules, fixed in code: 4 setup sets × 3 regime filters (none; Nifty above its 200-day EMA; that plus India
   VIX not in its top tercile) × 4 exit shapes (stop/target in ATR multiples: 1.5/3, 2/1.5, 2/2, 2.5/2.5) × 2 holding periods
   (5 or 10 trading days). Price-only, top 3 setups per decision day, real costs and portfolio sizing.
2. Choose on 2016–2022 only: eligible if total return > 0, win rate > 52% and at least 200 trades; pick the highest Sharpe.
3. Confirm on 2023 and on 1 Feb – 30 Jun 2025: total return > 0 and win rate > 50% in both.
4. Only a confirmed rule is scored on the test window, once.

## Result

**No candidate was eligible:** none of the 96 combined positive returns with a win rate above 52% on 2016–2022
(`report/figures/eval/v3_search.csv`). The best candidates made money, but with win rates of 50–51%.

**Disclosed change to the protocol:** after seeing step 2, and before any confirmation or test data, the requirement was
changed to "total return > 0 and at least 200 trades" (win-rate condition dropped), at the project owner's request
(`python -m src.evaluation.search_v3 --relaxed`). The rank-1 rule then became the v3 candidate:
all four setups, Nifty above its 200-day EMA, stop and target 2.5 × ATR, 10-day hold.

**Confirmation (`report/figures/eval/v3_confirm.csv`):**

| Window | Trades | Win rate | Profit factor | Return | Sharpe |
|---|---|---|---|---|---|
| 2016–2022 (selection) | 886 | 50.5% | 1.06 | +18.2% | 0.27 |
| 2023 | 160 | 53.1% | 1.48 | +18.3% | 1.55 |
| Feb–Jun 2025, price-only | 45 | 44.4% | 0.73 | −3.8% | −0.80 |
| Feb–Jun 2025, agents' accepted plans | 29 | 34.5% | 0.50 | −5.8% | −1.85 |

The rule passed 2023 but failed the Feb–Jun 2025 window, so under step 3 it was **not** scored on the test window.
The reported strategy stays v2 (`docs/STRATEGY_V2.md`).

For transparency, `v3_confirm.csv` also lists the train top-5 on both confirmation windows. Train ranks 4 and 5
(no breakouts, no regime filter, 2 × or 2.5 × ATR, 10-day hold) passed both windows. They were not adopted: the protocol
fixed the rank-1 rule before confirmation, and switching to a rule because it passed the confirmation windows would turn
those windows into a second selection set.

## What this shows

- With Indian delivery costs (about 0.25% per round trip), none of these swing setups on Nifty 50 stocks made money
  with a win rate above 52% over 2016–2022.
- A trend filter (Nifty above its 200-day EMA) and a 10-day hold made small positive returns in 2016–2023
  (about 2.5% a year), but that edge did not hold up in early 2025.
- The win rate mostly reflects the stop/target shape; profit factor and net return are the measures that matter.
