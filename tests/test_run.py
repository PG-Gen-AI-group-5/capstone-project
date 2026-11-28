"""Offline tests for run.py: resume rules, day-level errors, collect and the two-pass backtest."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import src.run as runmod
from src.llm.client import BudgetExceeded


def plan_row(pid: str, symbol: str, date: str, rationale: str = "Momentum setup.", direction: str = "up") -> dict:
    return {"plan_id": pid, "symbol": symbol, "trade_date": date, "setup": "breakout", "direction": direction,
            "take_trade": True, "confidence": 0.6, "holding_days": 5, "stop_pct": 0.03, "target_pct": 0.06,
            "reward_risk": 2.0, "ref_price": 100.0, "vol_forecast": 0.02, "rationale": rationale, "revision": 0,
            "citations": []}


def results_row(date: str, pid: str | None, plan: dict | None = None, error: str | None = None,
                verdict: dict | None = None) -> dict:
    row = {"trade_date": date, "n_setups": 1, "plan_id": pid}
    if plan is not None:
        row["plan"] = plan
    if verdict is not None:
        row["verdict"] = verdict
    if error is not None:
        row["error"] = error
    return row


def write_results(folder, rows) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_resume_done_days_require_all_rows_error_free(cfg):
    folder = runmod.run_dir(cfg, "r1")
    write_results(folder, [
        results_row("2025-07-15", "p1", plan_row("p1", "AAA", "2025-07-15")),
        results_row("2025-07-15", "p2", error="BudgetExceeded('LLM budget reached')"),
        results_row("2025-07-16", "p3", plan_row("p3", "AAA", "2025-07-16")),
        results_row("2025-07-17", "p4", error="TimeoutError()"),
    ])
    assert runmod.done_days(folder / "results.jsonl") == {"2025-07-16"}
    assert runmod.result_errors(folder) == 2


def test_collect_keeps_last_row_ignores_errors_and_counts_them(cfg):
    folder = runmod.run_dir(cfg, "r1")
    write_results(folder, [
        results_row("2025-07-15", "p1", plan_row("p1", "AAA", "2025-07-15", rationale="first attempt")),
        results_row("2025-07-15", "p1", plan_row("p1", "AAA", "2025-07-15", rationale="last attempt"),
                    verdict={"verdict": "revise", "rule_flags": ["LOW_RR"], "reasons": ["rr low"]}),
        results_row("2025-07-15", "p2", error="TimeoutError()"),
        results_row("2025-07-16", "p3", plan_row("p3", "BBB", "2025-07-16")),
    ])
    plans = runmod.collect(cfg, "r1")
    assert list(plans["plan_id"]) == ["p1", "p3"]
    assert plans.set_index("plan_id").loc["p1", "rationale"] == "last attempt"
    assert plans.attrs["errors"] == 1
    assert json.loads((folder / "collect.json").read_text(encoding="utf-8")) == {"plans": 2, "errors": 1}
    assert pd.read_parquet(folder / "plans.parquet").shape[0] == 2


def test_an_error_cleared_by_a_later_successful_retry_is_not_counted(cfg):
    folder = runmod.run_dir(cfg, "r1")
    write_results(folder, [
        results_row("2025-07-15", "p1", error="TimeoutError()"),
        results_row("2025-07-15", "p1", plan_row("p1", "AAA", "2025-07-15")),
        results_row("2025-07-16", "p2", error="TimeoutError()"),
    ])
    assert runmod.result_errors(folder) == 1                 # p2 never succeeded
    assert runmod.collect(cfg, "r1").attrs["errors"] == 1
    assert json.loads((folder / "collect.json").read_text(encoding="utf-8"))["errors"] == 1


def test_a_null_plan_error_is_cleared_by_a_later_row_for_that_day(cfg):
    folder = runmod.run_dir(cfg, "r1")
    write_results(folder, [
        results_row("2025-07-15", None, error="BudgetExceeded('LLM budget reached')"),
        results_row("2025-07-15", None),                     # the day ran with no plans: it succeeded
        results_row("2025-07-16", None, error="ValueError('boom')"),
    ])
    assert runmod.result_errors(folder) == 1


def test_run_day_writes_partial_rows_then_stops_on_budget(monkeypatch):
    from src.agents import planner

    monkeypatch.setattr(planner, "candidates", lambda desk, trade_date: pd.DataFrame())

    class Graph:
        def invoke(self, state):
            return {"results": [{"plan_id": "ok", "plan": {"take_trade": False}},
                                {"plan_id": "bad", "error": "BudgetExceeded('LLM budget reached')"}]}

    written = []
    with pytest.raises(BudgetExceeded):
        runmod.run_day(None, "2025-07-15", Graph(), write=written.extend)
    assert [r["plan_id"] for r in written] == ["ok", "bad"]
    assert written[0]["trade_date"] == "2025-07-15" and "error" in written[1]


def test_run_range_refuses_a_start_before_the_llm_cutoff(cfg):
    with pytest.raises(ValueError, match="before the LLM training cutoff"):
        runmod.run_range(cfg, "r1", "2025-01-01", "2025-01-31")


def test_cutoff_guard_uses_the_override_model_cutoff(cfg):
    with pytest.raises(ValueError, match="2026-03-31"):
        runmod.run_range(cfg, "r1", "2026-03-15", "2026-04-30", model="gemini-3.7-flash")


def test_cutoff_guard_passes_after_the_override_model_cutoff(cfg, monkeypatch):
    class DummyDesk:
        def __init__(self, *args, **kwargs):
            self.version = "v1"
            self.days = pd.date_range("2026-03-02", "2026-05-29", freq="B")
            self.llm = SimpleNamespace(usage=lambda: {"spent_inr": 0.0})

    monkeypatch.setattr(runmod, "Desk", DummyDesk)
    monkeypatch.setattr(runmod, "run_day", lambda desk, d, graph, write=None: [
        {"trade_date": d, "n_setups": 0, "plan_id": None}])
    monkeypatch.setattr("src.graph.build.day_graph", lambda desk, picks=None: None)

    folder = runmod.run_range(cfg, "r1", "2026-04-01", "2026-04-30", model="gemini-3.7-flash",
                              log=lambda *args: None)
    manifest = json.loads((folder / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"] == {"default": "gemini-3.7-flash", "forecaster": "gemini-3.7-flash"}
    assert manifest["llm_training_cutoff"] == "2026-03-31"


def test_resume_refuses_a_manifest_from_another_model(cfg):
    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True)
    (folder / "_manifest.json").write_text(json.dumps({
        "ablation": "full", "picks_from": None,
        "models": {"default": "gemini-3.7-flash", "forecaster": "gemini-3.7-flash"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="models="):
        runmod.run_range(cfg, "r1", "2026-04-01", "2026-04-30", model="gemini-2.5-flash")


def test_backtest_refuses_a_model_before_its_cutoff(cfg):
    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True, exist_ok=True)
    plans = pd.DataFrame([plan_row("p1", "AAA", "2026-04-01")])
    plans["verdict"] = "accept"
    plans.to_parquet(folder / "plans.parquet", index=False)
    with pytest.raises(ValueError, match="on or before the LLM training cutoff"):
        runmod.backtest(cfg, "r1", model="gemini-3.7-flash", log=lambda *args: None)


def test_backtest_allows_a_pre_cutoff_model_when_asked(cfg, monkeypatch):
    from src.backtest import engine
    from src.evaluation import trading

    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True, exist_ok=True)
    plans = pd.DataFrame([plan_row("p1", "AAA", "2026-04-01")])
    plans["verdict"] = "accept"
    plans.to_parquet(folder / "plans.parquet", index=False)

    def fake_backtest(sig, cfg, prices=None, start=None, end=None):
        trades = pd.DataFrame({"plan_id": list(sig["plan_id"]), "status": "filled"})
        return trades, pd.DataFrame(columns=["trade_date", "equity"])

    monkeypatch.setattr(engine, "run_backtest", fake_backtest)
    monkeypatch.setattr(trading, "trading_metrics", lambda *args, **kwargs: {"n_trades": 1})
    monkeypatch.setattr(trading, "bootstrap_trading", lambda *args, **kwargs: {})

    metrics = runmod.backtest(cfg, "r1", monitor=False, model="gemini-3.7-flash",
                              allow_pre_cutoff=True, log=lambda *args: None)
    assert metrics["n_trades"] == 1


def test_run_range_refuses_a_folder_from_another_ablation(cfg):
    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True)
    (folder / "_manifest.json").write_text(
        json.dumps({"ablation": "no_critic", "picks_from": "agents_test"}), encoding="utf-8")
    with pytest.raises(ValueError, match="ablation='no_critic'"):
        runmod.run_range(cfg, "r1", "2025-07-01", "2025-07-31")


def test_backtest_counts_errors_and_monitors_only_filled_trades(cfg, monkeypatch):
    from src.agents import exit_monitor
    from src.backtest import engine
    from src.evaluation import trading

    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True, exist_ok=True)
    plans = pd.DataFrame([plan_row("p1", "AAA", "2025-07-15"), plan_row("p2", "BBB", "2025-07-15")])
    plans["verdict"] = "accept"
    plans.to_parquet(folder / "plans.parquet", index=False)
    (folder / "_manifest.json").write_text(
        json.dumps({"ablation": "masked",
                    "models": {"default": "gemini-3.7-flash", "forecaster": "gemini-3.7-flash"}}),
        encoding="utf-8")
    write_results(folder, [results_row("2025-07-15", "p3", error="ValueError('boom')")])

    desks = []

    class DummyDesk:
        def __init__(self, *args, **kwargs):
            desks.append(kwargs)

    calls, monitored = [], []

    def fake_backtest(sig, cfg, prices=None, start=None, end=None):
        calls.append(list(sig["plan_id"]))
        status = ["filled" if pid == "p1" else "no_price" for pid in sig["plan_id"]]
        trades = pd.DataFrame({"plan_id": list(sig["plan_id"]), "status": status})
        return trades, pd.DataFrame(columns=["trade_date", "equity"])

    def fake_monitor(desk, trade):
        monitored.append(trade["plan_id"])
        return {"exit_open_day": None, "exit_decisions": []}

    monkeypatch.setattr(runmod, "Desk", DummyDesk)
    monkeypatch.setattr(exit_monitor, "run", fake_monitor)
    monkeypatch.setattr(engine, "run_backtest", fake_backtest)
    monkeypatch.setattr(trading, "trading_metrics", lambda *args, **kwargs: {"n_trades": 0})
    monkeypatch.setattr(trading, "bootstrap_trading", lambda *args, **kwargs: {})

    metrics = runmod.backtest(cfg, "r1", log=lambda *args: None)
    assert len(calls) == 2 and monitored == ["p1"]
    assert desks[0]["ablation"] == "masked"
    assert desks[0]["model"] == "gemini-3.7-flash"            # the Exit Monitor uses the manifest's model
    assert metrics["errors"] == 1 and metrics["monitor_exits"] == 0
    assert metrics["monitor_incomplete"] is False


def test_backtest_monitors_trades_that_only_the_later_pass_fills(cfg, monkeypatch):
    from src.agents import exit_monitor
    from src.backtest import engine
    from src.evaluation import trading

    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True, exist_ok=True)
    plans = pd.DataFrame([plan_row("p1", "AAA", "2025-07-15"), plan_row("p2", "BBB", "2025-07-15")])
    plans["verdict"] = "accept"
    plans.to_parquet(folder / "plans.parquet", index=False)
    write_results(folder, [])

    class DummyDesk:
        def __init__(self, *args, **kwargs):
            pass

    calls, monitored = [], []
    fills = [{"p1"}, {"p1", "p2"}, {"p1", "p2"}]        # pass 2 fills a trade pass 1 did not

    def fake_backtest(sig, cfg, prices=None, start=None, end=None):
        calls.append(list(sig["plan_id"]))
        filled = fills[min(len(calls) - 1, len(fills) - 1)]
        status = ["filled" if pid in filled else "no_price" for pid in sig["plan_id"]]
        return pd.DataFrame({"plan_id": list(sig["plan_id"]), "status": status}), \
            pd.DataFrame(columns=["trade_date", "equity"])

    def fake_monitor(desk, trade):
        monitored.append(trade["plan_id"])
        return {"exit_open_day": None, "exit_decisions": []}

    monkeypatch.setattr(runmod, "Desk", DummyDesk)
    monkeypatch.setattr(exit_monitor, "run", fake_monitor)
    monkeypatch.setattr(engine, "run_backtest", fake_backtest)
    monkeypatch.setattr(trading, "trading_metrics", lambda *args, **kwargs: {"n_trades": 0})
    monkeypatch.setattr(trading, "bootstrap_trading", lambda *args, **kwargs: {})

    runmod.backtest(cfg, "r1", log=lambda *args: None)
    assert len(calls) == 3                          # pass 1, pass 2, and the confirming pass
    assert monitored == ["p1", "p2"]


def test_backtest_flags_unmonitored_fills_when_the_pass_cap_is_hit(cfg, monkeypatch):
    from src.agents import exit_monitor
    from src.backtest import engine
    from src.evaluation import trading

    folder = runmod.run_dir(cfg, "r1")
    folder.mkdir(parents=True, exist_ok=True)
    plans = pd.DataFrame([plan_row(f"p{i}", "AAA", "2025-07-15") for i in range(1, 5)])
    plans["verdict"] = "accept"
    plans.to_parquet(folder / "plans.parquet", index=False)
    write_results(folder, [])

    class DummyDesk:
        def __init__(self, *args, **kwargs):
            pass

    calls = []
    fills = [{"p1"}, {"p1", "p2"}, {"p1", "p2", "p3"}, {"p1", "p2", "p3", "p4"}]

    def fake_backtest(sig, cfg, prices=None, start=None, end=None):
        calls.append(list(sig["plan_id"]))
        filled = fills[min(len(calls) - 1, len(fills) - 1)]     # each pass fills one more trade
        status = ["filled" if pid in filled else "no_price" for pid in sig["plan_id"]]
        return pd.DataFrame({"plan_id": list(sig["plan_id"]), "status": status}), \
            pd.DataFrame(columns=["trade_date", "equity"])

    def fake_monitor(desk, trade):
        return {"exit_open_day": None, "exit_decisions": []}

    monkeypatch.setattr(runmod, "Desk", DummyDesk)
    monkeypatch.setattr(exit_monitor, "run", fake_monitor)
    monkeypatch.setattr(engine, "run_backtest", fake_backtest)
    monkeypatch.setattr(trading, "trading_metrics", lambda *args, **kwargs: {"n_trades": 0})
    monkeypatch.setattr(trading, "bootstrap_trading", lambda *args, **kwargs: {})

    runmod.backtest(cfg, "r1", log=lambda *args: None)
    assert len(calls) == 4                          # three passes, then the final backtest
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["monitor_incomplete"] is True    # p4 was filled only by the final pass
