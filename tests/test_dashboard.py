"""The dashboard renders without an exception, on whatever data the repo has (task 19.1)."""
from __future__ import annotations

import json
import sqlite3
import time

import pandas as pd
import pytest

from src.config import ROOT

pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest

APP = str(ROOT / "src" / "dashboard" / "app.py")
PAGES = ["0 · Start here", "1 · Run the desk", "2 · Results", "3 · Explain a plan", "4 · Trade journal",
         "5 · Evaluation", "6 · Data status"]


def test_dashboard_starts_on_the_start_page() -> None:
    at = AppTest.from_file(APP).run(timeout=90)
    assert not at.exception
    assert at.sidebar.radio[0].options == PAGES
    assert at.sidebar.radio[0].value == "0 · Start here"


def test_every_page_runs() -> None:
    at = AppTest.from_file(APP).run(timeout=90)
    assert not at.exception
    for page in PAGES:
        at.sidebar.radio[0].set_value(page)
        at.run(timeout=90)
        assert not at.exception, f"{page}: {at.exception}"


def test_pages_show_their_one_line_question() -> None:
    from src.dashboard import text as T

    assert set(T.INTRO) == set(PAGES)
    for page, (_, question, bullets) in T.INTRO.items():
        assert question.endswith("?"), page
        assert 3 <= len(bullets) <= 5, page


# ---------------------------------------------------------------- friendly names
def test_friendly_labels() -> None:
    from src.dashboard import text as T

    assert T.label("agents_test") == "Agents, test window (Jul 2025 – Nov 2026)"
    assert T.label("agents_calib") == "Agents, calibration window (Feb – Jun 2025)"
    assert T.label("agents_test_v2") == "Agents, v2 rules (test)"
    assert T.label("abl_no_critic") == "Ablation: no critic"
    assert T.label("dashboard_live") == "Live runs (this dashboard)"
    assert T.label("baseline_buy_hold") == "Buy and hold (equal weight)"
    assert T.label("baseline_setups_top3_v2") == "Price-only setups, v2 rules"
    # the old legend showed "baseline: baseline_arima"; the prefix appears once at most
    assert T.label("baseline_arima") == "ARIMA"
    assert "baseline" not in T.label("baseline_nifty50").lower()


def test_takeaways_format_numbers_from_the_table() -> None:
    from src.dashboard import text as T

    main = pd.DataFrame([
        {"strategy": "agents", "n_trades": 4, "total_return": -0.2},
        {"strategy": "buy_hold", "n_trades": 0, "total_return": 0.05},
    ])
    sentence = T.results_takeaway(main, None)
    assert "-20.0%" in sentence and "5.0%" in sentence and "4 trades" in sentence


def test_tables_show_friendly_columns_and_units() -> None:
    from src.dashboard import text as T

    table = pd.DataFrame([{"strategy": "buy_hold", "win_rate": 0.5, "total_net_pnl": 1234.0,
                           "trade_date": "2025-07-01"}])
    shown = T.friendly(table)
    assert list(shown.columns) == ["Strategy", "Win rate", "Net P&L (INR)", "trade_date"]
    assert shown["Strategy"].iloc[0] == "Buy and hold (equal weight)"
    assert shown["Win rate"].iloc[0] == "50.0%"
    assert shown["Net P&L (INR)"].iloc[0] == "₹1,234"


def test_percent_columns_are_not_scaled_twice() -> None:
    from src.dashboard import text as T

    table = pd.DataFrame([{"n_plans": 497, "citation_coverage_pct": 73.8430583501006,
                           "quote_accuracy_pct": 100.0, "accepted_with_flags_pct": 86.45533141210375}])
    shown = T.friendly(table)
    assert shown["Citation coverage"].iloc[0] == "73.8%"
    assert shown["Quote accuracy"].iloc[0] == "100.0%"
    assert shown["Accepted with a flag"].iloc[0] == "86.5%"


def test_verdict_words_follow_the_numbers() -> None:
    from src.dashboard import text as T

    main = pd.DataFrame([{"strategy": "agents", "total_return": 0.10},
                         {"strategy": "buy_hold", "total_return": 0.05}])
    assert "The agents beat buy and hold" in T.gaps(main, None)[0]

    weak = pd.DataFrame([{"model": "arima", "horizon_days": 1, "accuracy": 0.52},
                         {"model": "lstm", "horizon_days": 1, "accuracy": 0.48}])
    assert "close to a coin toss" in T.direction_takeaway(weak)
    strong = pd.DataFrame([{"model": "arima", "horizon_days": 1, "accuracy": 0.72},
                           {"model": "lstm", "horizon_days": 1, "accuracy": 0.66}])
    assert "coin toss" not in T.direction_takeaway(strong)


def test_ablation_takeaway_names_its_sample_and_note() -> None:
    from src.dashboard import text as T

    note = "same days, no exit monitor, backtested from first to last common day"
    table = pd.DataFrame([
        {"strategy": "full", "plans": 129, "win_rate": 0.34, "sharpe": -2.32, "total_return": -0.055,
         "note": note},
        {"strategy": "no_critic", "plans": 129, "win_rate": 0.37, "sharpe": -4.68, "total_return": -0.126,
         "note": note},
    ])
    sentence = T.ablation_takeaway(table)
    assert "129 plans" in sentence and "1 Jul – 31 Oct 2025" in sentence
    assert f"Note: {note}." in sentence


def test_trial_runs_are_hidden(tmp_path, monkeypatch) -> None:
    from src.dashboard import data

    for name in ("agents_test", "gate5", "smoke_x", "daily", "baseline_arima", "dashboard_live"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(data, "RUNS_DIR", tmp_path)
    assert data.run_names("agent") == ["agents_test", "dashboard_live"]
    assert data.run_names("baseline") == ["baseline_arima"]


# ---------------------------------------------------------------- run the desk
def _results(folder, days: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_text(
        "".join(json.dumps({"trade_date": d, "plan_id": None}) + "\n" for d in days), encoding="utf-8")


def test_cached_day_detection(cfg, monkeypatch) -> None:
    from src.dashboard import run_desk as R

    _results(R.run_folder(cfg, "agents_test"), ["2025-07-10", "2025-10-29"])
    _results(R.run_folder(cfg, "agents_calib"), ["2025-03-03"])
    _results(R.run_folder(cfg, "dashboard_live"), ["2026-01-05"])
    assert R.is_cached(cfg, "2025-10-29")
    assert R.is_cached(cfg, "2025-03-03")
    assert R.is_cached(cfg, "2026-01-05")
    assert not R.is_cached(cfg, "2025-10-30")
    assert R.cost_note(True) == "Replay: free"
    assert R.cost_note(False).startswith("New day")


def test_a_day_with_an_error_row_is_not_cached(cfg) -> None:
    from src.dashboard import run_desk as R

    folder = R.run_folder(cfg, "agents_test")
    folder.mkdir(parents=True)
    (folder / "results.jsonl").write_text(
        json.dumps({"trade_date": "2025-10-29", "plan_id": "2025-10-29-BHARTIARTL", "error": "boom"}) + "\n",
        encoding="utf-8")
    assert not R.is_cached(cfg, "2025-10-29")


def test_one_background_thread_per_day(tmp_path, monkeypatch) -> None:
    from src import run
    from src.dashboard import run_desk as R
    from src.graph import build

    calls = []

    def slow_run_day(desk, trade_date, graph, write=None):
        calls.append(trade_date)
        time.sleep(0.3)
        return [{"trade_date": trade_date, "plan_id": None}]

    monkeypatch.setattr(R, "REGISTRY", {})
    monkeypatch.setattr(build, "day_graph", lambda desk: None)
    monkeypatch.setattr(run, "run_day", slow_run_day)
    collected = []
    first = R.run_day_in_background(object(), "2025-10-29", tmp_path, on_done=lambda: collected.append(1))
    second = R.run_day_in_background(object(), "2025-10-29", tmp_path, on_done=lambda: collected.append(1))
    assert first is second
    first.join(timeout=5)
    assert calls == ["2025-10-29"]
    assert collected == [1]
    assert R.run_state("2025-10-29")["status"] == "done"


def test_error_rows_are_not_reported_as_done(tmp_path, monkeypatch) -> None:
    from src import run
    from src.dashboard import run_desk as R
    from src.graph import build

    error = "retriever: LLM call failed after 3 attempts"
    monkeypatch.setattr(R, "REGISTRY", {})
    monkeypatch.setattr(R, "key_available", lambda: True)
    monkeypatch.setattr(build, "day_graph", lambda desk: None)
    monkeypatch.setattr(run, "run_day", lambda desk, day, graph, write=None: [
        {"trade_date": day, "plan_id": None, "error": error}])
    collected = []
    thread = R.run_day_in_background(object(), "2025-10-29", tmp_path, on_done=lambda: collected.append(1))
    thread.join(timeout=5)
    state = R.run_state("2025-10-29")
    assert state["status"] == "error"
    assert error in state["message"]
    assert collected == []


def test_min_date_follows_the_latest_configured_cutoff(cfg) -> None:
    from datetime import date

    from src.dashboard import run_desk as R

    assert R.min_date(cfg) == "2025-02-01"
    cfg.raw["llm"]["training_cutoffs"]["gemini-2.5-flash-lite"] = date(2025, 6, 30)
    assert R.min_date(cfg) == "2025-07-01"


def test_feature_days_start_after_the_training_cutoff(cfg) -> None:
    from src.dashboard import run_desk as R

    folder = cfg.derived_dir / "features_daily"
    folder.mkdir(parents=True)
    days = pd.to_datetime(["2025-01-15", "2025-02-03", "2025-02-04", "2025-02-05"])
    pd.DataFrame({"trade_date": days, "ready": [True, True, False, True]}).to_parquet(
        folder / "features_daily.parquet", index=False)
    found = R.feature_days(cfg)
    assert [str(d.date()) for d in found] == ["2025-02-03", "2025-02-05"]


def test_candidates_table_on_fake_data(monkeypatch) -> None:
    from src.agents import planner
    from src.dashboard import run_desk as R

    fake = pd.DataFrame({
        "symbol": ["AAA", "BBB"], "setup": ["pullback_uptrend", "momentum"], "ret_20": [0.04, -0.01],
        "rsi14": [0.51, 0.63], "rs_nifty_20": [0.02, -0.03], "n_important_10d": [2, 0],
        "results_ahead": [True, False],
    })
    monkeypatch.setattr(planner, "candidates", lambda desk, trade_date: fake)
    table = R.candidates_table(object(), "2025-10-29")
    assert list(table.columns) == R.CANDIDATE_COLUMNS
    assert table["Symbol"].tolist() == ["AAA", "BBB"]
    assert table["Setup"].tolist() == ["pullback uptrend", "momentum"]
    assert table["Results within 10 days"].tolist() == ["yes", "no"]


def test_candidates_table_when_nothing_is_found(monkeypatch) -> None:
    from src.agents import planner
    from src.dashboard import run_desk as R

    monkeypatch.setattr(planner, "candidates", lambda desk, trade_date: pd.DataFrame())
    table = R.candidates_table(object(), "2025-10-29")
    assert table.empty and list(table.columns) == R.CANDIDATE_COLUMNS


def test_append_rows_keeps_the_run_range_format(tmp_path) -> None:
    from src.dashboard import run_desk as R

    R.append_rows(tmp_path, [{"trade_date": "2025-10-29", "plan_id": None}])
    R.append_rows(tmp_path, [{"trade_date": "2025-10-29", "plan_id": "x"}])
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [r["plan_id"] for r in rows] == [None, "x"]


def test_live_steps_only_shows_this_day(tmp_path) -> None:
    from src.dashboard import run_desk as R

    lines = [
        {"trade_date": "2025-10-29", "ts": 10, "agent": "planner", "kind": "llm",
         "meta": {"cached": True, "cost_usd": 0.0}},
        {"trade_date": "2025-10-28", "ts": 20, "agent": "bull", "kind": "llm", "meta": {}},
        {"trade_date": "2025-10-29", "ts": 30, "agent": "bull", "kind": "llm", "meta": {"cached": False}},
    ]
    (tmp_path / "traces.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    steps = R.live_steps(tmp_path, "2025-10-29", since=15)
    assert steps["agent"].tolist() == ["bull"]
    assert "bull" in R.step_line(steps.iloc[0])


# ---------------------------------------------------------------- cache readers
def _cache_db(cfg, with_spent: bool) -> None:
    path = cfg.data_dir / "cache" / "llm.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE cache (key TEXT PRIMARY KEY, model TEXT, agent TEXT, response TEXT, in_tok INT, "
                "out_tok INT, cost_usd REAL, latency REAL, created REAL)")
    con.execute("INSERT INTO cache VALUES ('k1', 'm', 'critic', '{}', 100, 20, 0.30, 0, 0)")
    con.execute("INSERT INTO cache VALUES ('k2', 'm', 'critic', '{}', 50, 10, 0.20, 0, 0)")
    if with_spent:
        con.execute("CREATE TABLE spent (ts REAL, run_id TEXT, agent TEXT, model TEXT, cost_usd REAL)")
        con.execute("INSERT INTO spent VALUES (0, 'r', 'critic', 'm', 0.25)")
    con.commit()
    con.close()


def test_llm_usage_reads_the_cache_without_creating_tables(cfg, monkeypatch):
    from src.dashboard import data

    monkeypatch.setattr(data, "CFG", cfg)
    _cache_db(cfg, with_spent=False)
    usage = data.llm_usage()
    assert usage["spent_usd"] == 0.5                       # no spent table: the cache is the record
    assert usage["by_agent"] == [{"agent": "critic", "model": "m", "calls": 2, "in_tok": 150,
                                  "out_tok": 30, "cost_usd": 0.5}]
    con = sqlite3.connect(cfg.data_dir / "cache" / "llm.sqlite")
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert "spent" not in tables and "calls" not in tables


def test_llm_usage_prefers_the_spent_table(cfg, monkeypatch):
    from src.dashboard import data

    monkeypatch.setattr(data, "CFG", cfg)
    _cache_db(cfg, with_spent=True)
    assert data.llm_usage()["spent_usd"] == 0.25


def test_llm_usage_is_none_when_the_cache_is_missing(cfg, monkeypatch):
    from src.dashboard import data

    monkeypatch.setattr(data, "CFG", cfg)
    assert data.llm_usage() is None
