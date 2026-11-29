# Agentic Swing-Trade Intelligence for NSE Stocks

A multi-agent system that produces explainable 3–10 day swing-trade plans for Nifty 50 stocks.
Seven agents read only what was public before the forecast time, and every plan carries its evidence, citations and a Critic verdict.
The plans are compared with ARIMA, LSTM, TFT and simple baselines in a walk-forward backtest that charges Indian trading costs.

Architecture and interfaces: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Data sources and known gaps: [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md).
Tasks and open items: [WORK_PLAN.md](WORK_PLAN.md).

## 1. Team

| Member | Role | Owns |
| --- | --- | --- |
| Jithu Tagore | Project lead, agent architecture | `src/graph`, `src/tracing`, Planner and Exit Monitor, Docker, CI |
| Rudresh Narwal | Modelling, evaluation and agent integration | `src/models`, `src/backtest`, `src/evaluation`, `src/run.py`, `src/llm`, Critic agent |
| Sruthi Narayanan | Data engineering | `src/ingest`, `src/store`, `src/catalysts`, data-quality checks |
| Mridul Shan | Retrieval | `src/retrieval`, `src/memory`, the Retriever agent |
| Reventh Noel | Analysis and forecasting | setups, Bull and Bear agents, Forecaster, `TradePlan` |
| Guru Raghavendran | Dashboard and report | `src/dashboard`, explanation study, `report/` |

Submission files: [report/Agentic_Swing_Trade_Report.pdf](report/Agentic_Swing_Trade_Report.pdf) (report),
[report/Agentic_Swing_Trade_Presentation.pptx](report/Agentic_Swing_Trade_Presentation.pptx) (slides),
[docs/SUBMISSION.md](docs/SUBMISSION.md) (checklist).
Dashboard walkthrough (3-minute screen recording; shared with the dataset): `<VIDEO_LINK>`. Re-record it with
`python report/video/capture_dashboard.py` while the dashboard runs on port 8599.

## 2. Prerequisites

- Python 3.11 and about 2 GB of free disk (the virtual environment, torch, the derived tables).
- Docker, only if you want to run the dashboard or pipeline in a container.
- For new agent days: a Google Cloud project with Vertex AI enabled and a service-account JSON key.
  Cached runs, the backtest, the evaluation and the dashboard work without it.
- For data collection only: a free FRED API key. The collected tables are already in git, so you do not need one to run the pipeline.

## 3. Install

```
git clone <repo-url> afanc
cd afanc
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[all]"
cp .env.example .env                 # Windows: copy .env.example .env
```

Then put your own values in `.env` (it is git-ignored; no secret goes into any other file):

```
FRED_API_KEY=                        # free key, only for data collection
GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/outside/the/repo/vertex-key.json
```

`GOOGLE_APPLICATION_CREDENTIALS` is the path to your service-account key, kept outside the repository.

## 4. Code flow

```
 ingest ──► data/lake (Parquet) ──► DuckDB views ──► src.store: adjusted prices, as_of readers
                                                     │
   ┌─────────┬────────────┬────────────┬─────────────┼──────────┬───────────┬───────────┐
             ▼            ▼            ▼                        ▼           ▼
         features      labels      catalysts                retrieval    memory
             │            │            │                        │           │
             └─────┬──────┘            │                        │           │
                   ▼                   │                        │           │
  models: baselines, ARIMA,
  LSTM, TFT ──► forecasts ─────────────┴────────────────────────┴───────────┴───────────┤
                   │                                                                    ▼
                                 agents, LangGraph: Planner → Retriever → Bull ‖ Bear
                                 → rebuttal → Forecaster → Critic ⟲ (max 2 revisions)
                                 → Exit Monitor → trade plans + traces
                   ▼                                                                    │
        signals ─────► backtest (Indian costs) ◄────────────────────────────────────────┘
                                        │ trades, equity curve
                                        ▼
                            evaluation ──► report/figures/eval
                                        │
                                        ▼
                            dashboard (reads data/derived, data/runs)
```

Each stage writes Parquet to `data/derived/` (or a run folder) with a manifest, so stages can be built, checked and re-run on their own.

**The time rule.** The forecast for trading day `d` is made at 08:30 IST on `d`, and the trade is entered at the 09:15 open of `d`.
A record may inform that decision only if it was public before the forecast: `published_at < as_of`, or `known_from <= as_of` for macro values.
Prices therefore end at the close of `d−1`, because the bhavcopy is published at 18:00 IST.
The agents use an LLM with a documented January 2025 training cutoff, so they are scored only on windows that start after it (calibration February–June 2025, test July 2025 onwards).

## 5. Steps to run

Run from the repository root with the virtual environment active. Later steps read what earlier steps wrote.

```
# 1. DuckDB views over data/lake/ -> data/market.duckdb (once after cloning; they store absolute paths)
python -m src.ingest views

# 2. prices_adj, features_daily, labels, calendar -> data/derived/
python -m src.models prepare

# 3. six price models, walk-forward over the 2023 validation year ->
#    data/models/<model>/validation/ (weights, manifest) and data/derived/forecasts/<model>/validation.parquet
python -m src.models train --model all

# 4. the test-period freeze, run once; forecasts/<model>/test.parquet. Refused without --freeze
python -m src.models train --model all --period test --freeze

# 5. event memory -> data/derived/events/ (no command-line entry point exists)
python -c "from src.config import Config; from src.memory.events import build; print(build(Config.load()))"

# 6. embeddings -> data/vector/; needs the Vertex key, about Rs 5. Without it search falls back to BM25 + recency
python -m src.retrieval build

# 7. one day, all seven agents: prints the plans, writes data/runs/daily/traces.jsonl. Needs the Vertex key
python -m src.run day --date 2025-07-15

# 8. every second trading day of a window, resumable -> data/runs/<run_id>/ (section 8)
python -m src.run range --window calibration --run-id agents_calib     # 1 Feb - 30 Jun 2025
python -m src.run range --window test --run-id agents_test             # 1 Jul 2025 - latest data

# 9. Exit Monitor on the filled trades, then the backtest: signals, trades, equity, metrics.json in the run folder
python -m src.run backtest --run-id agents_test

# 10. baseline backtests, same decision days: data/runs/baseline_<name>/ and report/figures/eval/
python -m src.evaluation.compare

# 11. calibration, ablations, hidden-name gap, explanation checks, main table -> report/figures/eval/
python -m src.evaluation.agent_eval

# 12. spend so far, per agent and model
python -m src.run usage

# 13. dashboard on http://localhost:8501. Start at "0 · Start here"; "1 · Run the desk" runs the agents for a
#     chosen day (a day already run replays from the cache for free; a new day needs the Vertex key, about Rs 2-3)
streamlit run src/dashboard/app.py

# 14. tests and lint
pytest
ruff check src tests
```

`python -m src.evaluation.agent_eval` skips a part with a message when its run is missing, so it is safe to run before the agents have finished.

Ablations run on a sample of the test window (1 Jul – 31 Oct 2025), on the same stocks and days as `agents_test`.
`full` and `price_only` are read from `agents_test` and `baseline_setups_top3`; the others are separate runs
(the run id defaults to `abl_<ablation>`):

```
for a in no_critic single_analyst no_memory no_evidence masked; do
  python -m src.run range --ablation $a --picks-from agents_test --start 2025-07-01 --end 2025-10-31
done
```

Strategy rules and the model comparison (no extra LLM calls except the Gemini 3.7 run):

```
python -m src.evaluation.compare                      # baselines on the test window, incl. setups_top3 and its v2
python -m src.evaluation.search_v3                    # 96-rule search on 2016-2022 only (strict criteria)
python -m src.evaluation.search_v3 --relaxed          # the disclosed relaxed protocol (docs/STRATEGY_V3.md)
python -m src.run range --start 2026-04-01 --end 2026-11-06 --picks-from agents_test \
    --model gemini-3.7-flash --run-id agents_test_g37 # after Gemini 3.7's March 2026 cutoff
python -m src.run backtest --run-id agents_test_g37
python -m src.evaluation.agent_eval                   # every table and figure in report/figures/eval/
python report/build_report.py && python report/build_slides.py   # rebuild the PDF and the slides
```

`--picks-from` uses the same stocks and days as the full run; `--window` and `--start/--end` are not combined, because a window replaces the dates.
Step 10 tunes the baseline threshold on 2023 only and trades on the agents' decision days, so baselines and agents buy on the same days.

## 6. Module guide

| Package / file | What it does | Key files |
| --- | --- | --- |
| `src/ingest/` | Downloads NSE, FRED and GDELT data, tracks every task, builds the DuckDB views | `__main__.py`, `sources.py`, `runner.py`, `tracker.py`, `views.py` |
| `src/store/` | Store layer: corporate-action-adjusted prices, Parquet readers, `as_of` readers | `adjust.py`, `db.py`, `pit.py` |
| `src/features/` | Indicators, market regime, swing setups, ATR stop and target, feature table | `indicators.py`, `regime.py`, `setups.py`, `build.py` |
| `src/labels/` | Forward return, direction and volatility labels; period splits | `labels.py`, `splits.py` |
| `src/catalysts/` | Scheduled events during a hold: results, F&O expiry, RBI, Union Budget | `calendar.py` |
| `src/retrieval/` | Hybrid BM25 + embedding search over announcements, citation check, vector index | `search.py`, `__main__.py` |
| `src/memory/` | Event memory: how the stock reacted to similar past announcements | `events.py` |
| `src/models/` | Baselines, ARIMA, LSTM, TFT, walk-forward runner and model registry | `base.py`, `walkforward.py`, `baselines.py`, `arima.py`, `lstm.py`, `tft.py`, `__main__.py` |
| `src/llm/` | Vertex Gemini client: disk cache, cost log, budget cap, versioned prompts | `client.py`, `prompts/<agent>/v1.md` |
| `src/agents/` | The seven agents and the shared `Desk` they read data through | `planner.py`, `retriever.py`, `analysts.py`, `forecaster.py`, `critic.py`, `exit_monitor.py`, `desk.py` |
| `src/graph/` | LangGraph day and stock graphs: fan-out per stock, debate, Critic revise loop | `build.py` |
| `src/tracing/` | One JSON line per agent step and LLM call, replayable per plan | `writer.py` |
| `src/backtest/` | Signals, Indian costs, fills and exits, position sizing, trade journal, equity curve | `signals.py`, `costs.py`, `engine.py` |
| `src/evaluation/` | Direction and volatility metrics, bootstrap intervals, trading metrics, comparison, ablation and explanation checks | `metrics.py`, `bootstrap.py`, `trading.py`, `compare.py`, `agent_eval.py` |
| `src/analysis/` | Helpers for the EDA notebooks (event study, returns, inventory, macro, plots) | `event_study.py`, `returns.py`, `plots.py` |
| `src/dashboard/` | Streamlit pages: Start here, Run the desk (live agent run), Results, Explain a plan, Trade journal, Evaluation, Data status | `app.py`, `run_desk.py`, `text.py`, `data.py` |
| `src/run.py` | Agent runs: `day`, `range`, `backtest`, `usage` | |
| `src/config.py` | Settings from `config.yaml`, secrets from `.env`, project paths | |
| `src/contracts.py` | Pydantic objects passed between agents; every LLM output is validated against them | |

## 7. Data

In git, so a clone runs without downloading anything:

| Path | Contents |
| --- | --- |
| `data/lake/` | Clean Parquet tables: daily prices, index, announcements and their text, results, board meetings, insider trades, pledges, shareholding, FII/DII, macro, news |
| `data/manual/` | Hand-made CSVs: Nifty 50 universe, RBI decisions, special trading days |
| `data/ingest.sqlite`, `data/logs/` | Download tracker and collection logs |

Produced by the commands above, git-ignored: `data/raw/` (raw downloads), `data/derived/` (stage tables), `data/models/` (trained folds), `data/vector/` (embeddings), `data/cache/` (LLM responses), `data/runs/` (agent runs and backtests), `data/market.duckdb`.

Dataset link: `<DATASET_LINK>` (Google Drive, 115 MB zip). It holds `data/lake/`, `data/manual/`, `data/derived/`
(every stage table and model forecast), `data/runs/` (every agent run, baseline, trace and backtest used in the report),
`data/cache/` (the LLM response cache, so agent runs replay at no cost), `data/vector/`, `data/models/` and
`data/ingest.sqlite`. Unzip it at the repository root so the folders land in `data/`.

## 8. Outputs

`data/runs/<run_id>/` (agent runs):

| File | Contents |
| --- | --- |
| `results.jsonl` | One line per analysed stock: plan, evidence, debate, forecast, verdict |
| `plans.parquet` | One row per plan with direction, levels, confidence, citations, verdict, Critic flags |
| `traces.jsonl` | Every prompt, output, tool use and verdict step |
| `signals.parquet`, `trades.parquet`, `equity.parquet` | Backtest inputs, trade journal, daily equity |
| `metrics.json` | Trading metrics with bootstrap intervals |
| `_manifest.json`, `collect.json` | Run settings (window, ablation, prompt version, config hash, git commit) and row counts |

`data/runs/baseline_<name>/` hold the same backtest files for the baselines and benchmarks.

`report/figures/eval/`: `main_results.csv`, `baselines_test.csv`, `direction_test.csv`, `v1_vs_v2.csv`,
`significance.csv`, `cost_sensitivity.csv`, `critic_effect.csv`, `ablation.csv`, `calibration.csv`,
`calibration_summary.csv`, `hidden_name.csv`, `explain_checks.csv`, `explain_summary.csv`, `model_comparison.csv`,
`v3_search.csv`, `v3_confirm.csv`, `rating_sheet.csv` (with `rating_rubric.md`) and the figures
`equity_curves.png`, `v1_v2_equity.png`, `cost_sensitivity.png`, `critic_effect.png`, `calibration.png`.
Notebook `notebooks/models/16_agent_evaluation.ipynb` shows them in order and ends with numbered findings.
Notebooks 10–15 write the model figures to `report/figures/models/`.

## 9. LLM cost control

- Models: `gemini-2.5-flash-lite` for the Planner, Retriever, Bull, Bear and the Critic review; `gemini-2.5-flash` for the Forecaster (thinking off). Set in `config.yaml` under `llm.models`.
- Every response is cached on disk in `data/cache/llm.sqlite`, keyed by model, prompt, schema and temperature. A repeated call is free, so re-runs and dashboard replays cost nothing.
- A hard cap of ₹1,400 (`llm.budget_inr`) is checked before every call; the client raises instead of spending past it.
- Volume is limited in `config.yaml`: at most 3 picks per day (`agents.max_picks_per_day`), every second trading day (`agents.every_nth_day`), 16 parallel calls.
- `python -m src.run usage` prints spend per agent and model, cached versus new calls, and the remaining budget.

## 10. Docker

```
docker compose build
docker compose up -d dashboard        # http://localhost:8501
docker compose run --rm pipeline      # python -m src.run --help in the same image
```

Add the key file path to `.env` (or put it before the command) so the read-only mount resolves:

```
VERTEX_KEY_FILE=/absolute/path/outside/the/repo/vertex-key.json
```

`docker compose` refuses to start without it. The dashboard reads `data/` and `report/`; the key is needed only to run a new day on the Run the desk page and for commands that make new LLM calls. `./data` and `./report` are mounted read-write so runs and figures appear on the host.

## 11. Tests and checks

```
pytest                 # offline tests on small synthetic data, built in tests/conftest.py
ruff check src tests
```

The tests cover the price adjustment, point-in-time readers (a record planted after `as_of` must never be returned), features and labels, every model, the backtest costs and fills, the agent nodes and each Critic rule, evaluation, the CLI and the dashboard loaders. No test calls an LLM; `tests/` mirrors `src/`.

## 12. Results (test window 1 Jul 2025 – 6 Nov 2026, after Indian costs)

| Strategy | Trades | Win rate | Profit factor | Sharpe | Total return |
| --- | --- | --- | --- | --- | --- |
| Agents v1 | 198 | 40.4% | 0.68 | −1.47 | −15.7% |
| Agents v2 (rules fixed before scoring) | 158 | 45.6% | 0.69 | −1.35 | −12.6% |
| Price-only setups top-3, v2 | 267 | 50.2% | 0.87 | −0.60 | −8.6% |
| ARIMA (best price model) | 74 | 43.2% | 0.90 | −0.34 | −2.5% |
| Equal-weight buy-and-hold | – | – | – | 0.22 | +2.5% |
| Nifty 50 | – | – | – | −0.06 | −2.0% |

- The agents do not beat buy-and-hold after costs; the Sharpe gap is −1.71 (95% CI −3.33 to −0.20). Against the
  other baselines the difference is not significant on this window.
- Removing the evidence hurts most (win rate 28%); removing the Critic nearly doubles the loss.
- Quotes are exact in 100% of citations; masking company names and dates does not change direction accuracy.
- No rule found on 2016–2022 made money with a win rate above 52%; the relaxed candidate failed its Feb–Jun 2025
  check and was not scored ([docs/STRATEGY_V3.md](docs/STRATEGY_V3.md)).
- Gemini 3.7 Flash did worse than Gemini 2.5 on the same 218 plans (win rate 33.7% vs 44.9%).
- LLM spend for every run in the report: about ₹919 of the ₹1,400 cap.

## 13. Known limitations

- Survivorship bias: the universe is the current Nifty 50 list, applied to the whole history.
- No GDELT news history and no FII/DII history; results announcements have dates but no numbers, so the event memory of past reactions replaces a results surprise.
- The agent test window is about 16 months, so bootstrap intervals are wide.
- The LLM may know facts after its documented January 2025 cutoff. The hidden-name test (company name and dates masked) measures the effect; it is reported, not assumed away.
- The backtest is long-only; bearish calls are scored for direction only, because cash-market shorts cannot be held overnight.
- Strategy v2 was written after the v1 test results were known; it was chosen only from earlier data and scored once
  ([docs/STRATEGY_V2.md](docs/STRATEGY_V2.md)).
