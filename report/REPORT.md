<div class="cover">
<div class="cover-kicker">Capstone Project &mdash; Group 5</div>
<h1 class="cover-title">Agentic Swing-Trade Intelligence: A Multi-Agent System for Event-Driven, Explainable Swing-Trade Forecasting on NSE Stocks</h1>
<div class="cover-rule"></div>
<table class="cover-team">
<tr><td>Jithu Tagore</td><td>Project lead and agent architecture</td></tr>
<tr><td>Rudresh Narwal</td><td>Modelling, evaluation and agent integration lead</td></tr>
<tr><td>Sruthi Narayanan</td><td>Data engineering lead</td></tr>
<tr><td>Mridul Shan</td><td>Retrieval lead</td></tr>
<tr><td>Reventh Noel</td><td>Analysis and forecasting lead</td></tr>
<tr><td>Guru Raghavendran</td><td>Dashboard and report lead</td></tr>
</table>
<div class="cover-date">30 November 2026</div>
</div>

<div class="pb"></div>
<h1 class="nonum">Team Contribution Table</h1>

<!--CONTRIB_TABLE-->

<div class="pb"></div>
<h1 class="nonum">Table of Contents</h1>

<table class="toc">
<tr><td class="toc-n">1</td><td>Cover Page</td><td class="toc-p">@@1@@</td></tr>
<tr><td class="toc-n">2</td><td>Team Contribution Table</td><td class="toc-p">@@2@@</td></tr>
<tr><td class="toc-n">3</td><td>Table of Contents</td><td class="toc-p">@@3@@</td></tr>
<tr><td class="toc-n">4</td><td>Problem Statement</td><td class="toc-p">@@4@@</td></tr>
<tr><td class="toc-n">5</td><td>Objectives</td><td class="toc-p">@@5@@</td></tr>
<tr><td class="toc-n">6</td><td>Proposed Methodology and Solution</td><td class="toc-p">@@6@@</td></tr>
<tr><td class="toc-n sub">6.1</td><td>Data and the time rule</td><td class="toc-p">@@6.1@@</td></tr>
<tr><td class="toc-n sub">6.2</td><td>System architecture, retrieval and event memory</td><td class="toc-p">@@6.2@@</td></tr>
<tr><td class="toc-n sub">6.3</td><td>The seven agents and the LangGraph flow</td><td class="toc-p">@@6.3@@</td></tr>
<tr><td class="toc-n sub">6.4</td><td>The Critic</td><td class="toc-p">@@6.4@@</td></tr>
<tr><td class="toc-n sub">6.5</td><td>Baselines and the backtester</td><td class="toc-p">@@6.5@@</td></tr>
<tr><td class="toc-n sub">6.6</td><td>Evaluation design</td><td class="toc-p">@@6.6@@</td></tr>
<tr><td class="toc-n">7</td><td>Experiments and Implementation Details</td><td class="toc-p">@@7@@</td></tr>
<tr><td class="toc-n">8</td><td>Results</td><td class="toc-p">@@8@@</td></tr>
<tr><td class="toc-n sub">8.1</td><td>Price models on the test window</td><td class="toc-p">@@8.1@@</td></tr>
<tr><td class="toc-n sub">8.2</td><td>Agents against the baselines</td><td class="toc-p">@@8.2@@</td></tr>
<tr><td class="toc-n sub">8.3</td><td>The v2 rules and the v3 rule search</td><td class="toc-p">@@8.3@@</td></tr>
<tr><td class="toc-n sub">8.4</td><td>Transaction costs</td><td class="toc-p">@@8.4@@</td></tr>
<tr><td class="toc-n sub">8.5</td><td>Ablations</td><td class="toc-p">@@8.5@@</td></tr>
<tr><td class="toc-n sub">8.6</td><td>The Critic's effect</td><td class="toc-p">@@8.6@@</td></tr>
<tr><td class="toc-n sub">8.7</td><td>Calibration, hidden names and explanation quality</td><td class="toc-p">@@8.7@@</td></tr>
<tr><td class="toc-n sub">8.8</td><td>Worked example</td><td class="toc-p">@@8.8@@</td></tr>
<tr><td class="toc-n">9</td><td>Concluding Remarks</td><td class="toc-p">@@9@@</td></tr>
<tr><td class="toc-n">10</td><td>References</td><td class="toc-p">@@10@@</td></tr>
</table>

<div class="pb"></div>
# 4. Problem Statement

Indian equity prices move on information: quarterly results, board-meeting outcomes, RBI policy, the Union Budget, credit-rating actions, order wins, promoter and insider activity, and institutional flows. A swing trader who holds for three to ten trading days is not asking what a company is worth; the trader is asking which way the price will move over the next two weeks and how much can be lost if it moves the other way. Price-only time-series models — ARIMA, LSTM and, to a lesser extent, the Temporal Fusion Transformer — see past prices and volumes but not the announcement that arrived last night. Text models read the announcement but return a number without an audit trail, so a reviewer cannot tell a supported claim from a plausible-sounding one. The exploratory analysis adds a caution: on Nifty 50 data, company events change reliably *how much* a stock moves (results and board-meeting outcomes roughly double the day-0 move) but not reliably *which way* (2 of 45 directional event tests cleared a random-day control, about what chance gives). A text-driven system has to be judged on the plans it produces.

Three constraints shape any answer. The Indian cash market is long-only overnight, so bearish views can be scored for direction but not traded. Costs are large at a five-day horizon: securities transaction tax is 0.1% on each leg, stamp duty 0.015% on the buy, and exchange, SEBI, GST and depository charges follow, which makes a strategy that looks flat before costs lose money after them. And the evidence must be point-in-time: a model that has seen the day's close, or an announcement published after the forecast, is measuring nothing.

What a trader needs is a defensible plan — symbol, direction, entry reference, stop, target, holding period and confidence — with the evidence behind it, built only from information public before the open and evaluated net of Indian costs against buy-and-hold and price-only baselines.

# 5. Objectives

1. Produce, on each decision day, up to three trade plans for Nifty 50 stocks with a holding period of 3–10 trading days, each plan carrying entry reference, stop, target, confidence and the reasoning behind it.
2. Ground every plan in evidence: NSE announcements retrieved point-in-time, quoted exactly, with a citation check that rejects any quote that is not an exact substring of the source record.
3. Compare the plans with ARIMA, LSTM, TFT, a base-rate classifier, an MA-crossover rule, a swing-setup rule and two buy-and-hold benchmarks in one walk-forward backtest that charges Indian delivery costs.
4. Measure what each component contributes through an ablation: full system, price-only, no evidence, no event memory, single analyst and no Critic.
5. Evaluate the explanations themselves: citation coverage, quote accuracy, agreement between rationale and direction, and a human rating sheet.
6. Deliver a dashboard and a reproducible pipeline, so that a reader can inspect any plan, its debate, its Critic verdict and its realised trade.

# 6. Proposed Methodology and Solution

## 6.1 Data and the time rule

The universe is the current 50 Nifty 50 constituents, used for the whole history (a survivorship bias that Section 9 states). The lake holds 125,999 daily price rows from 1 January 2016 to 6 November 2026, the Nifty 50 index and India VIX, 74,876 exchange announcements with category and summary text (1 January 2016 – 7 November 2026), 5,625 results filings, 944 board meetings (26 April 2024 – 13 November 2026), 854 corporate actions, 100,848 insider-trade rows, 1,081 shareholding rows and five FRED macro series (14,140 rows). Announcement full text exists for a 14-document pilot only; the summaries are the evidence the agents read.

The time rule is enforced in the store, not in the prompts. A forecast for trading day *d* is made at 08:30 IST and the trade is entered at the 09:15 open of *d*. A record may inform that forecast only if `published_at < as_of`, or, for macro values, `known_from <= as_of` (FRED series carry a one-day lag). Because the bhavcopy is published at 18:00 IST, the price history available at 08:30 ends at the close of *d−1*. Every reader in `src/store/pit.py` takes an `as_of` argument, and a test plants a record dated after `as_of` and asserts that it is never returned. Prices are corporate-action adjusted, and no adjusted daily move above the 20% jump threshold remains on an ex-date. Raw prices are kept for the fill logic, so a split cannot create a false gap through a stop.

A catalyst calendar supplies scheduled events inside a planned hold: board meetings and results dates, F&O expiry (Thursday, moving to Tuesday from September 2025), the Union Budget and RBI policy dates. The Critic uses it as a flag and the Exit Monitor as a warning.

## 6.2 System architecture, retrieval and event memory

![Figure 1. Data path from collection to dashboard. Every arrow is a file written to disk, so any stage can be rebuilt and checked on its own.](figures/architecture.png)

Data is collected into a Parquet lake and exposed through DuckDB views; the point-in-time store above it serves adjusted prices, features, announcements, macro and calendar data. Five producers sit on the store: the feature and setup builder (39 indicators, market regime, four swing setups, ATR-based stop and target options), the catalyst calendar, the retrieval index, the event memory and the price models. The agent desk consumes all five and writes plans plus a trace of every prompt and verdict; the backtester turns plans into fills, the evaluation layer turns fills into tables, and the dashboard reads only files.

Retrieval is hybrid. Announcements are chunked and indexed with BM25 and with Vertex AI text embeddings (`text-embedding-005`), and both rankings are filtered by symbol and by `published_at < as_of` before they are merged; 16,446 documents are indexed. The Retriever returns at most eight evidence items with a cited summary. A citation is accepted only if its quote is an exact substring of the cited record, which makes a fabricated quotation a detectable event rather than a matter of judgement.

Event memory answers a question the price models cannot: how did this stock react the last time it published something similar? It holds 15,994 past announcements with their five-day abnormal return, grouped by event type, and `similar()` returns only windows that had closed before `as_of`. This substitutes for a results surprise, which the data does not contain: results filings carry dates but no figures.

## 6.3 The seven agents and the LangGraph flow

The day graph runs the Planner, which receives the day's setups, the regime snapshot, the recent plan history and the open positions, and selects at most three symbols (or declines to trade). A LangGraph `Send` then fans out one stock graph per pick, so plans never depend on each other and the whole day can be generated in parallel. Table 1 gives each agent's input and output.

| Agent | Input | Output |
|---|---|---|
| Planner | Setups, regime, recent plans, positions | Up to 3 symbols, or no trade |
| Retriever | Symbol, `as_of`, announcement index | 8 evidence items and a cited summary |
| Bull | Evidence, technicals, event memory | Thesis and cited claims |
| Bear | Same input as Bull, in parallel | Counter-thesis and cited claims |
| Rebuttals | Each case and its opposite | One rebuttal per case |
| Forecaster | Debate, ATR option set, model forecast | Direction, confidence, stop/target, hold days |
| Critic | Plan, evidence, catalysts, rules | Accept, revise or reject, with flags |
| Exit Monitor | Open position, new announcements | Hold or exit, with a reason |

![Figure 2. LangGraph topology. The day graph plans and fans out one stock graph per pick; the Critic loop is bounded at two revisions; the Exit Monitor runs during the hold.](figures/agent_graph.png)

Prices are never chosen by the language model. The Forecaster receives a small set of stop and target options computed from the 14-day ATR, and it selects one; it cannot write a level that the code did not offer. This keeps the risk geometry auditable and prevents the model from producing an arbitrary stop.

The language model is Gemini 2.5 Flash-Lite for the Planner, Retriever, Bull, Bear and the Critic review, and Gemini 2.5 Flash (thinking disabled) for the Forecaster, all through Vertex AI at temperature 0 with JSON output validated against Pydantic contracts. Both models have a documented knowledge cutoff of 31 January 2025, which is why every scored window starts after it.

## 6.4 The Critic

The Critic runs seven coded rule checks before any model review, so the cheap, decidable failures are caught deterministically:

| Code | Condition | Effect |
|---|---|---|
| `LOOKAHEAD` | Evidence or a cited record dated at or after `as_of` | Reject (hard) |
| `FAKE_CITATION` | A quote that is not an exact substring of its record | Revise (sticky) |
| `NO_CITATION` | A trade that leans on evidence but cites none of it | Revise |
| `LOW_RR` | Target/stop below the minimum reward-to-risk of 1.5 | Revise (sticky) |
| `CATALYST_IN_HOLD` | Results or a board meeting inside the planned hold | Revise |
| `OVERCONFIDENT` | Confidence above the 0.75 cap | Revise |
| `LOW_CONFIDENCE` | A long with confidence at or below 0.50 | Revise (sticky) |

After the rules, an LLM review reads the plan against the evidence and the debate and returns accept, revise with instructions, or reject; on a revision round it also sees the previous verdict. Revisions are capped at two. On the last round a model "revise" becomes a reject, sticky flags still reject, and non-sticky flags with a model "accept" are carried on the accepted plan, so the flag survives into the record.

## 6.5 Baselines and the backtester

Six price models are compared on the same test window: a base-rate classifier, an MA-crossover rule, historical volatility, ARIMA (maximum *p*, *q* of 2), an LSTM (64 hidden units, 2 layers, 60-day window) and a TFT (32 hidden units, 4 heads, 30-day window, five quantiles). All are walk-forward — ARIMA refits monthly, the others yearly, and a label-horizon gap keeps the training window from overlapping the forecast. Test-period forecasts were produced once, behind a freeze flag.

Every model goes through one signaller and one backtester. The signal is `P(up)` from the five-day forecast, with the threshold tuned on 2023 only and ignored when it produced fewer than 50 trades; the tuned thresholds were 0.50 for the base rate and the LSTM, 0.56 for the TFT and 0.58 for ARIMA, and no threshold for the MA rule. The exit rule is a stop at 1.5 × ATR14, a target at 3.0 × ATR14 and a five-day time exit. The backtester charges the full Indian delivery stack: brokerage of ₹20 per order (capped at 0.1% of order value), STT of 0.1% on both legs, NSE transaction charge of 0.00297%, SEBI fee of 0.0001%, stamp duty of 0.015% on the buy, 18% GST on brokerage and fees, and ₹15.93 depository charge per sell. Capital is ₹10,00,000, risk is 1% of equity per trade, at most ten positions are open and none exceeds 20% of equity.

Fills are deliberately pessimistic: when both the stop and the target are inside one day's range the stop hits first, a gap through the stop fills at the open rather than at the stop, no fill is allowed on a locked (circuit) open, and quantities are split-adjusted so a corporate action cannot manufacture a gap. Every metric in this report comes from this one engine.

## 6.6 Evaluation design

The periods are fixed and disjoint: training 2016–2022, validation 2023 (used for thresholds), agent calibration 1 February – 30 June 2025, and agent test 1 July 2025 – 6 November 2026, after the language model's January 2025 cutoff. The agent runs use every second trading day and at most three picks per day, which is a cost decision, and the baselines trade on exactly the same decision days so the comparison is like for like.

Metrics are win rate, profit factor, Sharpe ratio, maximum drawdown, CAGR and total return, with direction accuracy and F1 at 1 and 5 days and volatility MAE where volatility is forecast. Every headline trading number carries a 95% block-bootstrap interval; the significance test resamples whole days and reports the share of resamples in which one strategy's Sharpe exceeds another's. Further checks are Platt calibration, an ablation on identical days, a hidden-name test and per-plan explanation checks.

Procedural discipline matters most. Strategy v2 was written and committed before any v2 result on the test window existed and was not changed afterwards. The v3 search fixed 96 candidate rules in code, selected on 2016–2022, and refused to read data after 30 June 2025. Each rule set is scored once on the test window and chosen only from data before it, with one disclosure: v2 was written after the v1 test results were known (`docs/STRATEGY_V2.md`), so it is a second rule set scored once, not a blind bet.

# 7. Experiments and Implementation Details

The system is Python 3.11 with pandas and NumPy, DuckDB and Parquet for storage (no server), LangGraph for orchestration, the Vertex AI SDK for Gemini, Streamlit for the dashboard and pytest for tests. The suite holds 205 tests, all offline on small synthetic fixtures; no test calls a language model. Tests cover price adjustment, point-in-time readers, features and labels, every model, backtest costs and fills, each agent node, each Critic rule, evaluation, the CLI and the dashboard loaders.

| Run | Window | Decision days | Plans | Filled trades |
|---|---|---|---|---|
| `agents_calib` | 1 Feb – 30 Jun 2025 | 50 | 149 | 48 |
| `agents_test` (v1) | 1 Jul 2025 – 6 Nov 2026 | 168 | 497 | 198 |
| `agents_test_v2` | same plans, v2 execution rules | 168 | 497 | 158 |
| `agents_test_g37` | 1 Apr – 6 Nov 2026, Gemini 3.7 Flash | 75 | 218 | 89 |
| `abl_no_evidence`, `abl_no_memory`, `abl_single_analyst`, `abl_no_critic`, `abl_masked` | 1 Jul – 31 Oct 2025 | 43 | 129 each | 25–87 |

Cost control is part of the design, because a multi-agent system makes about eight model calls per candidate. Every response is cached on disk in SQLite, keyed by model, prompt, schema and temperature, so a repeated call is free and re-runs, the dashboard and the what-if page cost nothing. A hard cap of ₹1,400 is checked before every call and the client raises rather than overspending. Volume is three picks per day, every second trading day, with 16 parallel calls; plans for a day are independent, so days and stocks run in parallel and the backtester replays them sequentially. Total spend across all runs, including the Gemini 3.7 comparison, was ₹918.85 of the ₹1,400 cap.

The Streamlit dashboard reads only `data/` and `report/figures/eval/` and presents the equity curve against the baselines, the trade journal, plan cards with evidence and citations, the full agent trace for any plan, the event timeline, calibration and ablation pages, and a data-status page. The pipeline is reproducible from the README, from the DuckDB views and stage tables through model training, the agent runs, the backtest and the evaluation scripts.

![Figure 5. Dashboard Overview for `agents_test`: metrics, Sharpe interval and equity against the baselines.](figures/dashboard.png)

# 8. Results

## 8.1 Price models on the test window

| Model | Accuracy 1d | Accuracy 5d | Brier 1d | Vol MAE 5d |
|---|---:|---:|---:|---:|
| Base rate | 0.526 | 0.481 | 0.249 | — |
| MA crossover | 0.485 | 0.487 | 0.249 | — |
| ARIMA | 0.479 | 0.486 | 0.251 | 0.0080 |
| LSTM | 0.526 | 0.481 | 0.249 | 0.0050 |
| TFT | 0.521 | 0.484 | 0.288 | 0.0067 |

No price model earns its keep in direction. The base rate and the LSTM are identical at both horizons because both collapse to the majority class: on the test window the LSTM predicted "up" for 0.0% of one-day cases and 100% of five-day cases. ARIMA predicts up for 89.6% of one-day cases and 97.5% of five-day cases, so its accuracy sits below the base rate at one day despite a slightly higher F1. The TFT has a calibrated spread of probabilities and the worst Brier score (0.288 against 0.249), so its confidence is not informative. Volatility is the one thing the sequence models do better: the LSTM's five-day volatility MAE is 0.0050 against 0.0080 for ARIMA.

| Strategy | Trades | Win rate | Profit factor | Sharpe | Max DD | Total return |
|---|---:|---:|---:|---:|---:|---:|
| Buy and hold (equal weight) | — | — | — | 0.22 | −11.5% | +2.5% |
| Nifty 50 | — | — | — | −0.06 | −15.6% | −2.0% |
| Base rate | 609 | 35.0% | 0.83 | −0.74 | −23.5% | −14.6% |
| MA crossover | 572 | 34.8% | 0.82 | −0.82 | −24.0% | −14.5% |
| ARIMA | 74 | 43.2% | 0.90 | −0.34 | −8.3% | −2.5% |
| LSTM | 567 | 36.5% | 0.83 | −0.81 | −25.8% | −17.8% |
| TFT | 268 | 31.7% | 0.58 | −1.43 | −26.2% | −20.8% |
| Setups only | 475 | 38.9% | 0.77 | −1.16 | −23.4% | −20.0% |
| Setups top-3 (v1) | 295 | 41.4% | 0.74 | −1.32 | −21.6% | −19.9% |
| Setups top-3 (v2) | 267 | 50.2% | 0.87 | −0.60 | −17.0% | −8.6% |
| Agents (v1) | 198 | 40.4% | 0.68 | −1.47 | −19.6% | −15.7% |

Every active strategy lost money on the 16-month test window; the only positive results are the two passive benchmarks. High trade counts are the mechanism: the base rate, MA crossover and LSTM each opened more than 560 positions and paid ₹1.5–1.6 lakh in costs on ₹10 lakh of capital. ARIMA traded least and lost least among the models, but 74 trades do not support a claim of skill.

## 8.2 Agents against the baselines

The agents opened 198 trades on the v1 rules and lost 15.7% against +2.5% for equal-weight buy-and-hold and −2.0% for the Nifty 50 (Figure 3). The block bootstrap says the gap to buy-and-hold is real: the Sharpe difference is −1.71 with a 95% interval of [−3.33, −0.20], which excludes zero, and the agents beat buy-and-hold in only 0.8% of resamples. Against every other comparator the interval contains zero — Nifty 50 [−3.18, +0.26], ARIMA [−3.54, +1.48], TFT [−1.96, +1.69], setups top-3 v1 [−1.76, +1.29], setups top-3 v2 [−2.62, +0.96] — so the agents are significantly worse than buy-and-hold and not significantly different from the rest, on a window too short to separate strategies with Sharpe ratios near zero. (The −1.71 is computed pairwise on the 334 days where both equity curves exist: on those days the agents' Sharpe is −1.47 and buy-and-hold's +0.24, so it differs slightly from the −1.47 and 0.22 in the table rows, which use each curve's own full set of days.)

![Figure 3. Equity of the agents (v1, v2), buy-and-hold, the Nifty 50 and price-only top-3, from ₹10 lakh.](figures/eval/v1_v2_equity.png)

The agents do not add value against their own price-only counterpart. On v1 the agents (−15.7%) finished ahead of setups-only (−20.0%) and about level with setups top-3 v1 (−19.9%), but once the same v2 execution rules are applied to both, the price-only rule returns −8.6% and the agents −12.6%. The ordering flips: the cheaper rule that never reads a document beats the system that reads and debates one. That is the central negative result of the project.

## 8.3 The v2 rules and the v3 rule search

The v1 plans were generated before any test result existed, but their *execution* geometry was a default, not a decision. Strategy v2 changed the stop to 2.0 × ATR14 (clipped to 1–8% of entry), the target to 1.5 × ATR14, dropped breakouts, kept oversold bounces only with the Nifty above its 200-day EMA, and dropped pullbacks when India VIX was in its top tercile (cut-points fitted on 2016–2022). The rules were committed before any v2 test number was computed, and the same rules were applied to the price-only baseline so the comparison stayed like for like. They were, however, written after the v1 test results were known (disclosed in `docs/STRATEGY_V2.md`), so v2 is a second rule set scored once on the same window and judged on the same terms as v1.

| Strategy | Version | Trades | Win rate (95% CI) | Profit factor | Sharpe | Total return |
|---|---|---:|---|---:|---:|---:|
| Agents | v1 | 198 | 40.4% (33.8–47.4) | 0.68 | −1.47 | −15.7% |
| Agents | v2 | 158 | 45.6% (38.0–53.3) | 0.69 | −1.35 | −12.6% |
| Setups top-3 | v1 | 295 | 41.4% (35.9–47.1) | 0.74 | −1.32 | −19.9% |
| Setups top-3 | v2 | 267 | 50.2% (44.2–56.1) | 0.87 | −0.60 | −8.6% |

The v2 geometry did what it was designed to do: the win rate rose from 40.4% to 45.6% for the agents and from 41.4% to 50.2% for the price-only rule, and losses fell in both cases. It did not create an edge. Profit factor stayed below 1.0 for both, because the smaller target collects wins more often and loses more per loss; the win-rate improvement is a change in the shape of the payoff, not in the sign of the expectancy.

The v3 search tested 96 candidate rules fixed in code (four setup sets × three regime filters × four exit shapes × two holding periods) on 2016–2022 with real costs, requiring positive return, a win rate above 52% and at least 200 trades. Thirteen candidates made money and eight cleared 52%, but none did both: the best positive-return rule won 51.4% of its 869 trades. The protocol was then relaxed, before any confirmation or test data was read, to "positive return" only. The top rule (all four setups, Nifty above its 200-day EMA, 2.5 × ATR stop and target, 10-day hold) returned +18.2% on 2016–2022 at a 50.5% win rate, passed 2023 (+18.3%, 53.1%), and failed the February–June 2025 check at −3.8% with a 44.4% win rate on 45 trades, so it was never scored on the test window. The reported strategy remains v2.

## 8.4 Transaction costs

![Figure 4. Net return against a cost multiplier, test window; only price-only v2 is profitable at zero cost.](figures/eval/cost_sensitivity.png)

Costs are not a detail at this holding period; they are the result. The price-only v2 rule returns +3.8% with costs switched off and −8.6% at the real cost level, a break-even multiplier of 0.309: costs would have to fall to 31% of their actual value. The agents' v2 return moves from −5.4% at zero cost to −12.6% at full cost, and v1 from −6.8% to −15.7%. The frictionless column is negative for every agent variant and for the v1 price-only rule, so costs cannot be blamed for the whole gap to buy-and-hold; they decide the sign only for the one strategy that crosses, at less than a third of real costs.

## 8.5 Ablations

All six rows below cover the same days and backtest dates (1 July – 31 October 2025), so differences come from the removed component, not from the market. The price-only row is the exception on volume: it trades every setup on those days rather than at most three picks, hence 405 plans against 129.

| Variant | Plans | Filled trades | Win rate | Profit factor | Sharpe | Total return | Direction accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full system | 129 | 50 | 34.0% | 0.48 | −2.32 | −5.5% | 43.4% |
| No evidence | 129 | 25 | 28.0% | 0.23 | −4.06 | −6.7% | 48.1% |
| No event memory | 129 | 50 | 38.0% | 0.44 | −2.95 | −6.8% | 43.4% |
| Single analyst (no debate) | 129 | 87 | 35.6% | 0.57 | −2.67 | −7.6% | 40.3% |
| No Critic | 129 | 83 | 37.3% | 0.37 | −4.68 | −12.6% | 45.0% |
| Price only (no LLM) | 405 | 127 | 35.4% | 0.69 | −1.84 | −6.2% | 45.4% |

Removing evidence hurts most in quality: the win rate falls to 28.0% and the profit factor to 0.23, and the Critic rejects 103 of the 129 plans because it has nothing to check citations against. Removing the Critic nearly doubles the loss (−12.6% against −5.5%) by filling 83 trades instead of 50 from the same 129 plans. Removing event memory costs 1.3 points of return; removing the debate costs 2.1 points and pushes the win rate down to 35.6%. The price-only row loses slightly more than the full system but has the best Sharpe (−1.84), because it trades more and smaller. The full system's advantage over its components is not a return advantage; it is that it trades less, explains itself and can be audited.

## 8.6 The Critic's effect

On the test window the Critic accepted 248 plans and rejected 147. The accepted plans returned −0.31% on average and rose 44.4% of the time; the rejected plans returned −0.19% and rose 44.9% of the time. The difference is −0.12 points with a 95% interval of [−0.81, +0.56], and the calibration window repeats the pattern (69 accepted at +0.11%, 50 rejected at +0.04%, interval [−1.16, +1.36]). The Critic therefore does not pick winners. It controls risk through volume — it removed 37% of proposed trades on the test window and cut filled trades from 83 to 50 in the ablation — and it enforces the rules that code can check, such as a missing citation or a look-ahead record. It is a risk and hygiene layer, not an alpha source.

## 8.7 Calibration, hidden names and explanation quality

| Check | Result |
|---|---|
| Confidence calibration (Platt, fit on 120 calibration plans, scored on 400 test plans) | Brier 0.2634 raw → 0.2495 calibrated; mean confidence 0.551 → 0.492 |
| Hidden-name test (129 matched plans, company name and dates masked) | Take-trade agreement 75.2%, direction agreement 77.5%, mean absolute confidence change 0.079; masked direction accuracy 48.1% vs 43.4% unmasked |
| Explanation checks (497 plans) | Citation coverage 73.8%, quote accuracy 100.0% (367 plans citing at least one record, 0 invalid quotes) |
| Accepted plans carrying a rule flag at the final verdict | 3 of 347 (0.9%) |
| Gemini 3.7 Flash vs 2.5 (same 75 days, Apr–Nov 2026) | Take rate 58.3% vs 87.2%; accept rate 99.1% vs 65.6%; direction accuracy 40.1% vs 46.7%; 89 filled trades each; win rate 33.7% vs 44.9%; return −12.0% vs −0.3% |

The calibration sample is narrower than the plan count because only long calls with a realised outcome can be scored: that leaves 120 of the 149 calibration plans and 400 of the 497 test plans, since the rest are flat calls (29 and 91) or, for six test plans opened on 4 and 6 November 2026, have no completed five-day outcome at the data's end. The confidence scores were overconfident and the Platt fit corrected the level without inventing information: the mean falls from 0.551 to 0.492, close to the 44% observed up-rate, and the Brier score improves from 0.2634 to 0.2495. The hidden-name test is the leakage check that matters for a model with a January 2025 cutoff. Masking the company name and the dates changes the decision on a quarter of the plans, and the masked plans were slightly *more* accurate on direction (48.1% against 43.4%), the opposite of what memorisation would produce; with 129 plans that is evidence against strong memorisation, not proof of none.

Quote accuracy is exact by construction, because the checker compares substrings; the interesting number is coverage: only 73.8% of plans cite at least one retrieved record, so a quarter argue from technicals and event memory alone. Accepted plans almost never carry a surviving rule flag (3 of 347), so a flag is either fixed by a revision or turned into a rejection. The model comparison is a sanity check: Gemini 3.7 Flash, on the same 75 days and its own March 2026 cutoff, accepted more plans and did worse on every trading metric.

## 8.8 Worked example

The plan below is taken unchanged from `data/runs/agents_test`; every field is as recorded, the plan carries three citations (two shown), and the outcome is the filled trade from the same run.

| Item | Value |
|---|---|
| Plan | BHARTIARTL, trade date 29 October 2025 (forecast at 08:30 IST), setup `breakout`, direction up, confidence 0.60, hold 5 days |
| Plan levels | Reference ₹2,090.20; stop 2.49%; target 4.99%; reward-to-risk 2.0 (2.0 × ATR stop below, 3.0 × ATR target above entry at the open) |
| Citation 1 | *"Bharti Airtel Limited has informed the Exchange regarding a press release dated October 14, 2025, titled "Airtel partners with Google to establish India's first mega AI hub and data center in Visakhapatnam"."* — `nse:106406883` |
| Citation 2 | *"Bharti Airtel announces a strategic partnership with IBM to augment Airtel Cloud"* — `nse:106407993` |
| Bull thesis | Strategic partnerships in AI, data centres and spatial precision plus a strong breakout pattern make near-term upside more likely than the quant model's slightly sub-0.50 probability suggests. |
| Bear thesis | The stock is overextended at an RSI of 73 near its 52-week high, the partnerships are already public and probably priced, and similar "deal" events produced only modest abnormal returns. |
| Critic | Flag `CATALYST_IN_HOLD` (board meeting on 3 November inside the hold); two revision rounds; verdict accept — "The trade plan correctly acknowledges the 'CATALYST_IN_HOLD' flag." |
| Outcome | Entered ₹2,083.00 on 29 October, exited ₹2,113.30 on 4 November at the time exit after 5 days; +1.20% net of ₹483 costs. |

The example is representative rather than flattering: a real plan, a real debate, a Critic that asked for two revisions, and a gain of 1.20% that is smaller than the average loss the same system took. The stop was 2.49% away and the position was sized so that a stop-out costs about 1% of equity, the budget the engine enforces.

# 9. Concluding Remarks

1. **A complete, leakage-controlled multi-agent system was built and scored.** Seven agents, 497 test-window plans, 168 decision days, 198 filled trades, ₹918.85 of model spend against a ₹1,400 cap and 205 passing tests, on a point-in-time store whose readers are tested to reject any record published after the forecast time.
2. **The agents do not beat buy-and-hold after costs.** Agents v1 returned −15.7% against +2.5% for equal-weight buy-and-hold, with a Sharpe difference of −1.71 and a 95% interval of [−3.33, −0.20] that excludes zero. Against ARIMA, the TFT, the Nifty 50 and the setup rules the difference is not significant on this window.
3. **Execution geometry changes the win rate, not the sign.** The v2 rules, fixed before scoring, raised the agents' win rate from 40.4% to 45.6% and the price-only rule's from 41.4% to 50.2%, and cut the losses, but profit factor stayed below 1.0 in both cases.
4. **Costs decide the sign for the price-only rule.** Setups top-3 v2 goes from +3.8% at zero cost to −8.6% at real cost, with a break-even multiplier of 0.309.
5. **Evidence is the component that matters most for quality, the Critic for risk.** Removing evidence drops the win rate to 28.0% and the profit factor to 0.23; removing the Critic nearly doubles the loss by filling 83 trades instead of 50 from the same plans, while accepted and rejected plans end up with statistically indistinguishable outcomes.
6. **The explanations hold up better than the returns.** Quote accuracy is 100% and citation coverage 73.8%, calibration improves the Brier score from 0.2634 to 0.2495, and masking company names and dates does not improve accuracy, which argues against memorisation.
7. **A fixed-protocol (relaxed once, before confirmation) search found no edge and was stopped.** Of 96 candidate rules, 13 made money and 8 won more than 52% of trades on 2016–2022, but none did both; the relaxed candidate that passed 2023 failed February–June 2025 and was never scored on the test window.

Limitations. The universe is the current Nifty 50 list applied backwards, so survivorship bias inflates every long-only result. There is no GDELT or FII/DII history, and results filings carry dates but no figures. The agent test window is 16 months, which is why most Sharpe intervals straddle zero and why the ablation sample was cut to 43 days. Full announcement text exists for 14 pilot documents only. Two test-window plans failed with errors and are excluded from every table. The hidden-name test covers 129 plans and the human rating sheet was not completed, so explanation quality rests on the automated checks.

Future work follows from these limits: point-in-time results figures and flow data, a longer post-cutoff window as it accumulates, a cost-aware signal rule that trades only when expected edge exceeds the round trip, and a Critic trained on realised outcomes rather than rules alone. The evaluation harness is the durable contribution: it scores any change on the same days, costs and benchmarks, without the rules moving underneath.

# 10. References

<div class="refs" markdown="1">

National Stock Exchange of India. Corporate announcements, bhavcopy and index files, 2016–2026. https://www.nseindia.com

Federal Reserve Bank of St. Louis. FRED economic data: DGS10, VIXCLS, DEXINUS, DTWEXBGS, DCOILBRENTEU. https://fred.stlouisfed.org

LangChain. LangGraph: stateful multi-actor applications with LLMs. https://langchain-ai.github.io/langgraph/

Google Cloud. Vertex AI Gemini models and text embeddings. https://cloud.google.com/vertex-ai/generative-ai/docs

Lim, B., Arik, S. O., Loeff, N., and Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.

Box, G. E. P., and Jenkins, G. M. (1970). *Time Series Analysis: Forecasting and Control*. Holden-Day.

</div>
