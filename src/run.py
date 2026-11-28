"""Agent runs (tasks 13.4–13.6) and their backtest.

    python -m src.run day --date 2025-07-15                       one day, all 7 agents
    python -m src.run range --window test --run-id agents_test    every Nth trading day of a window, resumable
    python -m src.run range --window test --run-id abl_no_critic --ablation no_critic --picks-from agents_test
    python -m src.run range --window test --run-id agents_g37 --picks-from agents_test --model gemini-3.7-flash
    python -m src.run backtest --run-id agents_test               exit monitor + backtest + metrics
    python -m src.run usage                                       LLM spend so far

Output: data/runs/<run_id>/ results.jsonl (one line per analysed stock), traces.jsonl, plans.parquet,
signals.parquet, trades.parquet, equity.parquet, metrics.json, manifest.json.
Plans never depend on the portfolio, so days run in parallel; the portfolio is simulated afterwards.
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.agents.desk import Desk
from src.config import Config
from src.llm.client import LLM, BudgetExceeded, training_cutoff
from src.store.db import config_hash, write_manifest

_lock = threading.Lock()


def run_dir(cfg: Config, run_id: str) -> Path:
    return cfg.data_dir / "runs" / run_id


def agent_models(cfg: Config, model: str | None = None) -> dict[str, str]:
    """Effective agent -> model map; an override sends every agent to that one model."""
    return {agent: model or m for agent, m in cfg["llm"]["models"].items()}


def _read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _unresolved_errors(rows: list[dict]) -> int:
    """Error rows with no later successful row for the same plan_id (trade_date when plan_id is null)."""
    later_ok: set = set()
    count = 0
    for r in reversed(rows):
        key = r.get("plan_id") or r.get("trade_date")
        if "error" in r:
            if key not in later_ok:
                count += 1
        elif key:
            later_ok.add(key)
    return count


def result_errors(folder: Path) -> int:
    """Errors that stand: a row counts only when a later run of the same plan (or day) did not succeed."""
    return _unresolved_errors(_read_results(folder / "results.jsonl"))


def done_days(path: Path) -> set[str]:
    """Days whose every row is error-free; a day with any error row is retried on resume."""
    by_day: dict[str, list[dict]] = {}
    for r in _read_results(path):
        by_day.setdefault(r.get("trade_date"), []).append(r)
    return {d for d, rows in by_day.items() if d and not any("error" in r for r in rows)}


def decision_days(desk: Desk, start, end, every: int) -> list[str]:
    d = desk.days[(desk.days >= pd.Timestamp(start)) & (desk.days <= pd.Timestamp(end))]
    return [str(x.date()) for x in d[::every]]


def run_day(desk: Desk, trade_date: str, graph, write=None) -> list[dict]:
    """Run one day. `write(rows)` persists the day's rows before a budget stop, so the successful
    stocks are kept; the error rows leave the day not-done, so a resume retries it."""
    from src.agents.planner import candidates
    c = candidates(desk, trade_date)
    cands = [] if c.empty else c.drop(columns=["as_of"], errors="ignore").to_dict("records")
    out = graph.invoke({"trade_date": trade_date, "candidates": cands, "results": []})
    rows = [{"trade_date": trade_date, "n_setups": len(cands), **r} for r in out.get("results", [])] or \
        [{"trade_date": trade_date, "n_setups": len(cands), "plan_id": None}]
    if any("BudgetExceeded" in str(r.get("error", "")) for r in rows):
        if write is not None:
            write(rows)
        raise BudgetExceeded("LLM budget reached")
    return rows


def run_range(cfg: Config, run_id: str, start, end, ablation: str = "full", picks_from: str | None = None,
              every: int | None = None, workers: int | None = None, allow_pre_cutoff: bool = False,
              model: str | None = None, log=print) -> Path:
    from src.graph.build import day_graph
    models = agent_models(cfg, model)
    cutoff_date = training_cutoff(cfg, models.values())
    cutoff = pd.Timestamp(cutoff_date) + pd.Timedelta(days=1)
    if not allow_pre_cutoff and pd.Timestamp(start) < cutoff:
        used = sorted(set(models.values()))
        raise ValueError(f"start {start} is before the LLM training cutoff {cutoff_date} of {used}; "
                         f"the first allowed day is {cutoff.date()}. Pass allow_pre_cutoff=True "
                         f"(--allow-pre-cutoff) to run it anyway")
    folder = run_dir(cfg, run_id)
    manifest = folder / "_manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        for key, value in (("ablation", ablation), ("picks_from", picks_from), ("models", models)):
            if old.get(key) != value:
                raise ValueError(f"run '{run_id}' already ran with {key}={old.get(key)!r}, not {value!r}; "
                                 f"use a new --run-id")
    desk = Desk(cfg, folder, run_id, ablation=ablation, model=model)
    picks = None
    if picks_from:
        p = pd.read_parquet(run_dir(cfg, picks_from) / "plans.parquet")
        picks = p.groupby("trade_date")["symbol"].apply(list).to_dict()
        days = sorted(d for d in picks if pd.Timestamp(start) <= pd.Timestamp(d) <= pd.Timestamp(end))
    else:
        days = decision_days(desk, start, end, every or cfg["agents"]["every_nth_day"])
    graph = day_graph(desk, picks)
    out_path = folder / "results.jsonl"
    done = done_days(out_path)
    todo = [d for d in days if d not in done]
    write_manifest(folder, run_id=run_id, ablation=ablation, picks_from=picks_from, start=str(start), end=str(end),
                   days=len(days), prompt_version=desk.version, models=models,
                   llm_training_cutoff=str(cutoff_date),
                   config_hash=config_hash(cfg["agents"], cfg["llm"]))
    log(f"{run_id}: {len(days)} decision days, {len(done)} already done, {len(todo)} to run ({ablation})")

    def write_rows(rows):
        with _lock, open(out_path, "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, default=str) + "\n" for r in rows)

    workers = workers or max(1, cfg["llm"]["concurrency"] // cfg["agents"]["max_picks_per_day"])
    pool = ThreadPoolExecutor(workers)
    try:
        futs = {pool.submit(run_day, desk, d, graph, write_rows): d for d in todo}
        for i, f in enumerate(as_completed(futs), 1):
            write_rows(f.result())
            if i % 10 == 0 or i == len(todo):
                log(f"  {i}/{len(todo)} days, spent Rs {desk.llm.usage()['spent_inr']}")
    except BudgetExceeded:
        pool.shutdown(wait=False, cancel_futures=True)
        log("  budget reached: stopping; the partial day is retried on resume")
        raise
    pool.shutdown()
    collect(cfg, run_id)
    return folder


def collect(cfg: Config, run_id: str) -> pd.DataFrame:
    """results.jsonl -> plans.parquet (one row per analysed stock, plan + verdict flattened).

    The last row per plan_id wins (resumes append later attempts); error rows are ignored and counted
    in `plans.attrs["errors"]` and in collect.json unless a later row retried the same plan (or day)
    successfully."""
    folder = run_dir(cfg, run_id)
    rows = _read_results(folder / "results.jsonl")
    by_plan: dict[str, dict] = {}
    errors = _unresolved_errors(rows)
    for r in rows:
        if "error" in r:
            continue
        if r.get("plan") and r.get("plan_id"):
            by_plan[r["plan_id"]] = r
    recs = []
    for r in by_plan.values():
        p, v = r["plan"], r.get("verdict") or {}
        recs.append({**{k: p[k] for k in ("plan_id", "symbol", "trade_date", "setup", "direction", "take_trade",
                                           "confidence", "holding_days", "stop_pct", "target_pct", "reward_risk",
                                           "ref_price", "vol_forecast", "rationale", "revision")},
                     "n_citations": len(p["citations"]), "verdict": v.get("verdict"),
                     "rule_flags": ",".join(v.get("rule_flags", [])), "critic_reasons": " | ".join(v.get("reasons", [])),
                     "sentiment": (r.get("evidence_summary") or {}).get("sentiment"),
                     "event_type": (r.get("evidence_summary") or {}).get("event_type"),
                     "n_evidence": len(r.get("evidence") or []),
                     "bull_strength": (r.get("bull") or {}).get("strength"),
                     "bear_strength": (r.get("bear") or {}).get("strength")})
    cols = ["plan_id", "symbol", "trade_date", "setup", "direction", "take_trade", "confidence", "holding_days",
            "stop_pct", "target_pct", "reward_risk", "ref_price", "vol_forecast", "rationale", "revision",
            "n_citations", "verdict", "rule_flags", "critic_reasons", "sentiment", "event_type", "n_evidence",
            "bull_strength", "bear_strength"]
    plans = pd.DataFrame(recs, columns=cols)
    plans = plans.sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    plans.attrs["errors"] = errors
    (folder / "collect.json").write_text(json.dumps({"plans": len(plans), "errors": errors}), encoding="utf-8")
    plans.to_parquet(folder / "plans.parquet", index=False)
    return plans


def _signals(trades_in: pd.DataFrame, run_id: str) -> pd.DataFrame:
    return pd.DataFrame({"plan_id": trades_in["plan_id"], "symbol": trades_in["symbol"],
                         "signal_date": pd.to_datetime(trades_in["trade_date"]), "side": "long",
                         "stop_pct": trades_in["stop_pct"], "target_pct": trades_in["target_pct"],
                         "max_hold_days": trades_in["holding_days"], "source": run_id,
                         "confidence": trades_in["confidence"], "exit_open_day": trades_in["exit_open_day"]})


def backtest(cfg: Config, run_id: str, monitor: bool = True, accepted_only: bool = True,
             model: str | None = None, allow_pre_cutoff: bool = False, log=print) -> dict:
    """Backtest to find the filled trades, run the Exit Monitor on them, then backtest again.

    A monitor exit or an earlier fill changes the cash available, so pass 2 can fill trades pass 1 did not.
    Those are monitored too and the backtest repeats, at most two extra rounds, until the monitored set
    covers the filled set. The Exit Monitor uses --model, or else the model the run's manifest recorded.
    An explicit --model is refused when the run's first signal date is on or before that model's training
    cutoff + 1 day, unless --allow-pre-cutoff is passed."""
    from src.agents import exit_monitor
    from src.backtest.engine import run_backtest
    from src.evaluation.trading import bootstrap_trading, trading_metrics
    folder = run_dir(cfg, run_id)
    plans = pd.read_parquet(folder / "plans.parquet")
    if model is not None:
        cutoff_date = training_cutoff(cfg, [model])
        cutoff = pd.Timestamp(cutoff_date) + pd.Timedelta(days=1)
        first = pd.to_datetime(plans["trade_date"]).min()
        if not allow_pre_cutoff and first <= cutoff:
            raise ValueError(f"run '{run_id}' first signal date {first.date()} is on or before the LLM "
                             f"training cutoff {cutoff_date} + 1 day of {model}; pass "
                             f"--allow-pre-cutoff to backtest it anyway")
    trades_in = plans[plans["take_trade"] & (plans["verdict"].eq("accept") if accepted_only else True)].copy()
    trades_in["exit_open_day"] = float("nan")
    ablation, models = "full", agent_models(cfg)
    manifest = folder / "_manifest.json"
    if not manifest.exists():
        manifest = folder / "manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        ablation, models = info.get("ablation", "full"), info.get("models") or models
    model = model or models.get("exit_monitor") or models["default"]
    sig = _signals(trades_in, run_id)
    trades, equity = None, None
    monitored: set[str] = set()
    monitor_incomplete = False
    if monitor and len(trades_in):
        desk, monitored = None, set()
        for _ in range(3):                       # pass 1, pass 2 and at most two extra rounds
            first, first_eq = run_backtest(sig, cfg, start=plans["trade_date"].min(), end=None)
            new = set(first.loc[first["status"] == "filled", "plan_id"]) - monitored
            rows = trades_in[trades_in["plan_id"].isin(new)].to_dict("records") if new else []
            if not rows:                         # every filled trade has had its monitor check
                trades, equity = first, first_eq
                break
            desk = desk or Desk(cfg, folder, run_id, ablation=ablation, model=model)
            with ThreadPoolExecutor(cfg["llm"]["concurrency"]) as pool:
                outs = list(pool.map(lambda p, d=desk: exit_monitor.run(d, p), rows))
            opens = trades_in["exit_open_day"].copy()
            decisions = (trades_in["exit_decisions"] if "exit_decisions" in trades_in
                         else pd.Series("", index=trades_in.index, dtype=object)).copy()
            for p, o in zip(rows, outs):
                hit = trades_in["plan_id"] == p["plan_id"]
                if o["exit_open_day"] is not None:
                    opens[hit] = o["exit_open_day"]
                decisions[hit] = json.dumps(o["exit_decisions"])
            trades_in["exit_open_day"], trades_in["exit_decisions"] = opens, decisions
            monitored |= {p["plan_id"] for p in rows}
            sig = _signals(trades_in, run_id)
    if trades is None:                           # the extra-round cap was hit: backtest the final signals
        sig = _signals(trades_in, run_id)
        trades, equity = run_backtest(sig, cfg, start=plans["trade_date"].min(), end=None)
        filled = set(trades.loc[trades["status"] == "filled", "plan_id"]) if "status" in trades else set(trades["plan_id"])
        monitor_incomplete = bool(monitor and filled - monitored)        # cap hit with unmonitored fills
    sig.to_parquet(folder / "signals.parquet", index=False)
    trades.to_parquet(folder / "trades.parquet", index=False)
    equity.to_parquet(folder / "equity.parquet", index=False)
    m = trading_metrics(trades, equity, capital=cfg["backtest"]["capital"])
    m["intervals"] = bootstrap_trading(trades, equity)
    m["plans"], m["trades_proposed"] = len(plans), int(plans["take_trade"].sum())
    m["accepted"] = int((plans["take_trade"] & plans["verdict"].eq("accept")).sum())
    m["monitor_exits"] = int(trades_in["exit_open_day"].notna().sum())
    m["monitor_incomplete"] = monitor_incomplete
    m["errors"] = result_errors(folder)
    (folder / "metrics.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    log(json.dumps({k: v for k, v in m.items() if k != "intervals"}, default=str))
    return m


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m src.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("day")
    d.add_argument("--date", required=True)
    d.add_argument("--run-id", default="daily")
    r = sub.add_parser("range")
    r.add_argument("--window", choices=["calibration", "test"])
    r.add_argument("--start")
    r.add_argument("--end")
    r.add_argument("--run-id", help="default: abl_<ablation> for an ablation run")
    r.add_argument("--ablation", default="full")
    r.add_argument("--picks-from")
    r.add_argument("--every", type=int)
    r.add_argument("--model", help="LLM for every agent (default: llm.models in config.yaml)")
    r.add_argument("--allow-pre-cutoff", action="store_true",
                   help="allow a start date before the LLM training cutoff (not for scored runs)")
    b = sub.add_parser("backtest")
    b.add_argument("--run-id", required=True)
    b.add_argument("--no-monitor", action="store_true")
    b.add_argument("--all-proposed", action="store_true", help="ignore the Critic's verdict (no-critic ablation)")
    b.add_argument("--model", help="LLM for the Exit Monitor (default: the model in the run's manifest)")
    b.add_argument("--allow-pre-cutoff", action="store_true",
                   help="allow --model even when the run's first signal is on or before its training cutoff")
    sub.add_parser("usage")
    a = ap.parse_args(argv)
    cfg = Config.load()
    if a.cmd == "usage":
        print(json.dumps(LLM(cfg).usage(), indent=2))
    elif a.cmd == "day":
        from src.graph.build import day_graph
        desk = Desk(cfg, run_dir(cfg, a.run_id), a.run_id)
        for row in run_day(desk, a.date, day_graph(desk)):
            p, v = row.get("plan") or {}, row.get("verdict") or {}
            print(f"{row.get('plan_id')}: {p.get('direction')} take={p.get('take_trade')} conf={p.get('confidence')} "
                  f"stop={p.get('stop_pct')} target={p.get('target_pct')} hold={p.get('holding_days')} "
                  f"-> critic {v.get('verdict')} {v.get('rule_flags')}\n   {p.get('rationale')}")
        print(json.dumps(desk.llm.usage()["spent_inr"]), "INR spent in total")
    elif a.cmd == "range":
        run_id = a.run_id
        if run_id is None:
            if a.ablation == "full":
                ap.error("range: --run-id is required, or pass --ablation <name> to default to abl_<name>")
            run_id = f"abl_{a.ablation}"
        start, end = cfg["agents"]["windows"][a.window] if a.window else (a.start, a.end)
        end = end or "2100-01-01"
        run_range(cfg, run_id, start, end, a.ablation, a.picks_from, a.every,
                  allow_pre_cutoff=a.allow_pre_cutoff, model=a.model)
    elif a.cmd == "backtest":
        backtest(cfg, a.run_id, monitor=not a.no_monitor, accepted_only=not a.all_proposed, model=a.model,
                 allow_pre_cutoff=a.allow_pre_cutoff)


if __name__ == "__main__":
    main()
