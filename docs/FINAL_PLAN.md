# Final submission plan (deadline 30 Nov 2026)

> **Final status, 29 Nov 2026: complete.** Every phase below was built, reviewed and run. Sections 2–4 are kept as the
> plan written on 28 Nov; this box is the current state.
>
> | Phase | Result |
> |---|---|
> | 1 Foundations | Point-in-time readers, setups, catalyst calendar, event memory, retrieval, backtester — all tested |
> | 2 Agents | 7 agents on Vertex AI Gemini 2.5, LangGraph flow, traces, Critic with 7 coded rules, runner with resume |
> | 3 Runs | Calibration (Feb–Jun 2025, 149 plans), test (Jul 2025 – Nov 2026, 497 plans), 5 ablations, hidden-name test, Gemini 3.7 Flash comparison; LLM spend ≈ ₹919 of ₹1,400 |
> | 4 Evaluation | Baselines on the test window, v2 rules fixed before scoring, significance tests, cost sensitivity, Critic effect, calibration, explanation checks, v3 search (no rule passed), notebook 16 |
> | 5 Delivery | Report PDF (12 pages), slides (17), README help file, Docker, dataset zip; checklist in `docs/SUBMISSION.md` |
>
> Tests: `pytest` 209 passed, `ruff check src tests` clean. All work is in PR #2.
> Headline: the agents do not beat buy-and-hold after costs (Sharpe gap −1.71, 95% CI −3.33 to −0.20); v2 lifted
> the agents' win rate from 40.4% to 45.6% and the price-only rule's to 50.2%.

Written 28 Nov 2026 from a full read of the repo, `WORK_PLAN.md`, the project brief and the submission guideline.
Status is backed by what exists in the repo and what runs, not by intent.

---

## 1. Rudresh Narwal: hardened role (Modelling and Evaluation Lead)

The brief listed four loose duties. Hardened, each has an owned package, an output file and a check that proves it.

| # | Deliverable | Package / output | Proof (done when) |
|---|---|---|---|
| R1 | Price baselines: base rate, MA crossover, historical volatility, ARIMA, LSTM, TFT, all walk-forward with a label-horizon gap | `src/models/`, `data/derived/forecasts/<model>/{validation,test}.parquet` + manifests | Same forecast schema for every model; test forecasts made once (freeze, task 16.9) |
| R2 | Baselines turned into trade signals with one shared rule (p_up threshold tuned on 2023 only, ATR stop/target) | `src/backtest/signals.py` | Every baseline and the agents go through the same backtester |
| R3 | Walk-forward backtester with Indian costs: STT, exchange charges, SEBI fee, stamp duty, GST, DP charge; entry at the 09:15 open; stop/target/time exits; stop first when both hit on one day; gap through stop fills at the open; no fill on a locked (circuit) open; split-safe fills | `src/backtest/` | Hand-calculated trades and a broker-calculator cost case pass in `tests/test_backtest.py` |
| R4 | Portfolio: ₹10 lakh capital, 1% risk per trade, max 10 open positions, max 20% per position; daily equity curve and trade journal | `data/runs/<run_id>/{trades,equity}.parquet` | Equity never negative; cash + positions reconcile every day (test) |
| R5 | Critic agent: 7 rule checks with codes (LOOKAHEAD, FAKE_CITATION, NO_CITATION, LOW_RR, CATALYST_IN_HOLD, OVERCONFIDENT, LOW_CONFIDENCE) + an LLM review; verdict accept / revise / reject; max 2 revise rounds | `src/agents/critic.py` | Each rule has a test; a planted future document is rejected |
| R6 | Metrics: accuracy, F1, Brier, vol MAE/RMSE; win rate, profit factor, Sharpe, max drawdown, CAGR, exposure; block-bootstrap 95% intervals | `src/evaluation/` | Metric functions tested; every headline number has an interval |
| R7 | Ablation: full system vs price-only (setups, no LLM), no news/evidence, single analyst (no debate), no critic, no memory | `data/runs/ablation_*` + `report/figures/eval/ablation.csv` | One table, same stocks and days |
| R8 | Confidence calibration: Platt scaling fitted on the calibration window, applied to the test window; reliability curve | `src/evaluation/calibration.py` | Brier before vs after on the test window |
| R9 | Leakage checks: agent results scored only after the LLM's training cutoff; hidden-name test on a sample (company name and dates masked) | `report/figures/eval/hidden_name.csv` | Masked vs unmasked gap reported |

---

## 2. What exists today (verified 28 Nov)

`pytest`: 92 passed. `ruff`: clean. `python -m src.models prepare`: 126k stock-days, 50 stocks, 2016-01-01 → 2026-11-06, in 8 s.

| Section | Status | Evidence / gap |
|---|---|---|
| 1 Setup | **Mostly done** | config, timeutil, tracker, tests. Missing: `contracts.py`, CI, Docker, LLM choice |
| 2 Prices | **Done** | 2,687 trading days × 50 stocks; adjusted series (49 corporate-action events, 0 jumps on event days) |
| 3 Announcements | **Partial** | 74,876 announcements with category + summary (good agent evidence). PDF text only for the 14 pilot docs. Results have dates but no numbers |
| 4 Flows / macro | **Partial** | FRED 5 series done. FII/DII: 1 day only (history source never found). RBI policy CSV is empty |
| 5 News (GDELT) | **Missing** | 14 pilot rows only |
| 6 Store | **Partial** | Lake, DuckDB views, tracker, coverage done. Point-in-time readers (6.6) and leakage tests (6.7) missing |
| 7 Catalyst calendar | **Missing** | Inputs exist: 944 board meetings (Apr 2024 → Nov 2026), corporate actions, holidays |
| 8 Retrieval | **Missing** | |
| 9 Event memory | **Missing** | `src/analysis/event_study.py` has the window maths to reuse |
| 10 Features / setups | **Partial** | 39 indicators + regime done. Setup detector and ATR entry/stop/target (10.3–10.5) missing |
| 11 LLM layer | **Missing** | |
| 12 Agents (7) | **Missing** | |
| 13 LangGraph orchestration | **Missing** | |
| 14 Trace logging | **Missing** | |
| 15 What-if, calibration | **Missing** | |
| 16 Baselines | **Done (validation)** | 6 models on 2023. Finding: no price model beats the base rate (LSTM collapses to "always up", TFT below 50% at 5d). Test-period freeze (16.9) not run |
| 17 Backtester | **Missing** | |
| 18 Evaluation | **Partial** | Direction/vol metrics + bootstrap done; trading metrics, ablation, explanation checks missing |
| 19 Dashboard | **Missing** | |
| 20 Delivery | **Missing** | Report PDF, PPT, README help file, dataset link, Docker |

**Bottom line:** about 40% built. The data and price-model half is real and tested; the agent half the project is named after does not exist yet. Nothing runs end to end.

---

## 3. Decisions taken to finish by 30 Nov

| Topic | Decision | Why |
|---|---|---|
| LLM | Gemini 2.5 Flash-Lite for Planner, Retriever, Bull, Bear, Critic review; Gemini 2.5 Flash (thinking off) for the Forecaster. Vertex AI, project from the service-account key in `.env` (`GOOGLE_APPLICATION_CREDENTIALS`, never committed) | Documented training cutoff **January 2025** → longest clean window; cheapest models on the account |
| Clean windows | Agent **calibration** window 1 Feb → 30 Jun 2025; agent **test** window 1 Jul 2025 → 6 Nov 2026 (latest data). Baselines scored on the same test window | Everything the agents are scored on is after the LLM cutoff; calibration fitted before it is applied |
| Budget | Hard cap **₹1,400** (config `llm.budget_inr`), enforced by the client before every call; target spend ≈ ₹800. Every response cached on disk, so re-runs and the dashboard cost nothing | User limit ₹1,000–1,500 |
| Cost control | Planner picks at most 3 stocks/day from those with a setup; agents run on every 2nd trading day in the windows; ablations that need new LLM calls run on a 120-candidate sample | ≈ 8 calls per candidate × ~700 candidates |
| Evidence | NSE announcement summaries (74,876 rows) are the main evidence; GDELT history is dropped (stated as a limitation); news from the pilot only | 760 GB GDELT backfill is not possible in 2 days |
| Retrieval | Hybrid: BM25 + Vertex `text-embedding` vectors in a NumPy store, both filtered by symbol and `published_at < as_of` | Delivers the promised vector store without a server |
| Results surprise | Not available (no results numbers). Replaced by event memory: the stock's past reactions to results announcements | Honest substitute |
| Speed | Plans for all days are generated in parallel (16 threads; a plan never depends on the portfolio). The backtester then runs sequentially over plans. The Exit Monitor is rule-based, with an LLM call only when an important announcement arrives for an open position | ~10k calls finish in ~20 min instead of hours |
| Trade side | Long-only in the backtest; bearish calls scored for direction only | Cash-market shorts can't be held overnight |

---

## 4. Implementation plan

Each step lists what gets built, the check that proves it, and its state. Prototype code already exists for
phase 1 and part of phase 2. It was written before this plan was approved: it stays uncommitted and gets reviewed against
the plan. Nothing is committed or pushed until you approve.

### Phase 1: foundations (no LLM cost)

| # | Build | Check | State |
|---|---|---|---|
| 1.1 | `src/contracts.py`: pydantic Evidence, Citation, AnalystCase, ForecastOut, TradePlan, CriticVerdict, PlannerOut, ExitDecision | Imported by every agent | prototype |
| 1.2 | `src/store/pit.py`: point-in-time readers (announcements, news, board meetings, features, prices) | Leakage test: a record planted after `as_of` is never returned | prototype, **test missing** |
| 1.3 | `src/features/setups.py`: 4 setups (breakout, pullback, momentum, oversold bounce); ATR stop and target options | ~9.5 setups per decision day, measured over Feb 2025 – Nov 2026 | prototype, **test missing** |
| 1.4 | `src/catalysts/calendar.py`: results meetings, F&O expiry (Thursday, then Tuesday from Sep 2025), Union Budget, RBI dates | Query returns INFY's board meeting on 23 Jul 2025 | prototype; **RBI CSV still empty** |
| 1.5 | `src/memory/events.py`: 15,994 past events with their 5-day abnormal return; `similar()` uses only windows that closed before `as_of` | Leakage test | prototype, **test missing** |
| 1.6 | `src/retrieval/`: BM25 + text-embedding-005 vectors (16,446 docs, under ₹5); citation checker (the quote must be an exact substring) | A fake quote is flagged | prototype, **test missing** |
| 1.7 | `src/backtest/` + `src/evaluation/trading.py`: Indian costs, gap/stop/target/time/monitor exits, circuit lock, split-safe fills, portfolio sizing, metrics with bootstrap | 19 tests, hand-calculated costs, equity reconciles to 0 | **done, tested** |

### Phase 2: agents and orchestration

| # | Build | Check | State |
|---|---|---|---|
| 2.1 | `src/llm/client.py`: Vertex Gemini, JSON validated against pydantic, SQLite cache, cost log, hard ₹ budget cap | A repeated call is free; the cap blocks new calls | prototype, works |
| 2.2 | Seven agents with versioned prompts (`src/llm/prompts/<agent>/v1.md`): Planner (LLM picks ≤3 of the day's setups), Retriever (cited summary + context), Bull and Bear (opening + rebuttal), Forecaster (picks among code-made stop/target options), Critic (6 coded rules + LLM review, ≤2 revise rounds), Exit Monitor (LLM only when new announcements arrive during the hold) | Unit test per Critic rule; a planted future document is rejected | prototype; **Forecaster citation bug found** (it cites the bull/bear cases instead of evidence) |
| 2.3 | `src/graph/build.py` (LangGraph): day graph Planner → Send fan-out; stock graph Retriever → Bull ‖ Bear → rebuttals → Forecaster → Critic ⟲ | Each path (accept, revise, reject) has a test | prototype, ran 1 day |
| 2.4 | `src/tracing/`: every prompt, output, tool call and verdict as JSONL | A plan's full debate can be replayed | prototype |
| 2.5 | `src/run.py`: `day`, `range` (parallel days, resume), `backtest`, `usage` | One day runs: done, ₹2 for 3 stocks | prototype |

**Gate before spending:** run 5 calibration days and show you plan quality, cost per day and the fix rate of the Critic, then start the full runs.

### Phase 3: experiments (LLM spend happens here)

| # | Run | Days | Est. cost |
|---|---|---|---|
| 3.1 | Baseline models: test-period freeze (16.9) and tuning of the signal threshold on 2023 | 2024 → Nov 2026 | ₹0 (**running now**) |
| 3.2 | Agents, calibration window (1 Feb – 30 Jun 2025) | ~50 decision days | ~₹100 |
| 3.3 | Agents, test window (1 Jul 2025 – 6 Nov 2026), plus the Exit Monitor | ~170 decision days | ~₹350 |
| 3.4 | Ablations on the same stocks and days: no critic (₹0, reuses plans), price only (₹0), no evidence, no memory, single analyst | 60-day sample for the 3 paid ones | ~₹200 |
| 3.5 | Hidden-name test (names and dates masked) | 120 plans | ~₹40 |
| **Total** | | | **~₹700; hard cap ₹1,400** |

### Phase 4: evaluation (Rudresh)

| # | Output |
|---|---|
| 4.1 | One results table on the same test window: agents vs buy-and-hold (Nifty, equal weight), MA crossover, ARIMA, LSTM, TFT, setups only. Columns: trades, win rate, profit factor, Sharpe, max drawdown, CAGR, costs, direction accuracy/F1 (1-day, 5-day), vol MAE; 95% bootstrap intervals |
| 4.2 | Ablation table; calibration (Platt fitted on the calibration window, reliability curve on the test window); hidden-name gap |
| 4.3 | Explanation checks per plan: citation coverage, quote accuracy, whether the rationale agrees with the direction; the 60-plan rating sheet for the team's human study |
| 4.4 | Notebook `notebooks/models/16_agent_evaluation.ipynb` + figures in `report/figures/eval/` |

### Phase 5: product and submission

| # | Deliverable (guideline item) |
|---|---|
| 5.1 | Streamlit dashboard: overview and equity vs baselines, trade journal, plan cards with evidence, agent trace viewer, event timeline, what-if simulator (live LLM, cached), calibration and ablation, data status (C, demo) |
| 5.2 | README as the help file: code flow, setup, run steps, module guide, prerequisites (E); Dockerfile + compose |
| 5.3 | Report PDF, 5–10 pages: cover, contribution table with page numbers, TOC, problem, objectives, method, implementation, results, conclusion (A) |
| 5.4 | PPT in the same order, sized for 6 × 2 = 12 minutes (B) |
| 5.5 | Dataset link: the GitHub repo's `data/lake/` (already in git) + a zipped copy of `data/derived` and `data/runs` on Drive (D: you upload it; I prepare the zip) |
| 5.6 | Tests and ruff green; one commit per phase on this branch; PR to `main` only when you approve |

### Timeline (deadline 30 Nov)

| When | Phases |
|---|---|
| 29 Nov morning | Phase 1 tests, phase 2 fixes, 5-day gate |
| 29 Nov afternoon | Phase 3 runs (parallel, ~1 h), phase 4 |
| 29 Nov evening | Dashboard, README, Docker |
| 30 Nov morning | Report PDF + PPT, final check from a clean clone |

## 5. Known limitations to state in the report

- Survivorship bias: current Nifty 50 constituents.
- No GDELT news history and no FII/DII history; no results numbers.
- Agent test window is 16 months; intervals are wide.
- LLM self-knowledge after its cutoff is assumed absent; checked with the hidden-name test.
