"""Agent evaluation (tasks 15.2, 18.4-18.8): outcomes, calibration, ablations, hidden-name test,
explanation checks, the human rating sheet and the main results table.

    python -m src.evaluation.agent_eval

Reads data/runs/<run_id>/ and the derived labels table; writes report/figures/eval/. A part is
skipped with a message when its run is missing, so the command is safe before the agents have run.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.engine import load_prices, run_backtest
from src.backtest.rules import run_v2
from src.config import Config
from src.contracts import Citation, Evidence
from src.evaluation import compare
from src.evaluation.stats import cost_sensitivity, critic_effect, paired_sharpe_diff, win_rate_test
from src.evaluation.trading import bootstrap_trading, trading_metrics
from src.retrieval.search import check_citations
from src.store.db import read_table

EVAL_DIR = "report/figures/eval"
KINDS = ("announcement", "news", "catalyst", "memory", "setup")
ABLATIONS = (("no_evidence", "abl_no_evidence"), ("no_memory", "abl_no_memory"),
             ("single_analyst", "abl_single_analyst"))
NO_CRITIC_RUN = "abl_no_critic"
ABLATION_NOTE = "same days, no exit monitor, backtested from first to last common day"
EQUITY_RUNS = (("agents_test", "agents_test"), ("baseline_buy_hold", "buy_hold"),
               ("baseline_nifty50", "nifty50"), ("baseline_arima", "arima"),
               ("baseline_tft", "tft"), ("baseline_setups_only", "setups_only"),
               ("baseline_setups_top3", "setups_top3"))


# ---------------------------------------------------------------- files and outcomes
def run_dir(cfg: Config, run_id: str):
    return cfg.data_dir / "runs" / run_id


def _read_plans(cfg: Config, run_id: str) -> pd.DataFrame | None:
    path = run_dir(cfg, run_id) / "plans.parquet"
    if not path.exists():
        print(f"skip: run '{run_id}' has no plans.parquet at {path}")
        return None
    plans = pd.read_parquet(path)
    if plans.empty:
        print(f"skip: run '{run_id}' has an empty plans.parquet")
        return None
    plans["trade_date"] = pd.to_datetime(plans["trade_date"])
    plans["holding_days"] = pd.to_numeric(plans["holding_days"], errors="coerce")
    return plans.reset_index(drop=True)


def read_results(cfg: Config, run_id: str) -> list[dict]:
    """results.jsonl, last row per plan_id wins (resumes append), errors dropped."""
    path = run_dir(cfg, run_id) / "results.jsonl"
    if not path.exists():
        return []
    by_plan: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" in row or not row.get("plan"):
            continue
        plan_id = row.get("plan_id") or (row["plan"] or {}).get("plan_id")
        if plan_id:
            by_plan[plan_id] = row
    return list(by_plan.values())


def _load_labels(cfg: Config) -> pd.DataFrame | None:
    try:
        labels = read_table(cfg, "labels", layer="derived")
    except FileNotFoundError as exc:
        print(f"skip: labels table is not available ({exc})")
        return None
    labels["trade_date"] = pd.to_datetime(labels["trade_date"])
    return labels


def attach_outcomes(plans: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Join realised fwd_ret_{h} / up_{h} at each plan's holding_days, plus up_1 and up_5."""
    p = plans.copy()
    p["trade_date"] = pd.to_datetime(p["trade_date"])
    lab = labels.drop_duplicates(["symbol", "trade_date"]).set_index(["symbol", "trade_date"])
    keys = pd.MultiIndex.from_arrays([p["symbol"].astype(str), p["trade_date"]])
    h = pd.to_numeric(p["holding_days"], errors="coerce")
    fwd = pd.Series(np.nan, index=p.index, dtype=float)
    up = pd.Series(np.nan, index=p.index, dtype=float)
    for hh in sorted(h.dropna().unique()):
        hh = int(hh)
        mask = h == hh
        if f"fwd_ret_{hh}" in lab.columns:
            fwd[mask] = lab[f"fwd_ret_{hh}"].reindex(keys[mask]).to_numpy()
        if f"up_{hh}" in lab.columns:
            up[mask] = lab[f"up_{hh}"].reindex(keys[mask]).to_numpy()
    p["fwd_ret"], p["up"] = fwd, up
    for k in (1, 5):
        col = f"up_{k}"
        p[col] = lab[col].reindex(keys).to_numpy() if col in lab.columns else np.nan
    p["direction_sign"] = np.where(p["direction"].astype(str).str.lower().eq("up"), 1, -1)
    p["correct"] = np.where(p["up"].notna(), (p["direction_sign"] > 0) == (p["up"] > 0.5), np.nan)
    return p


def direction_accuracy(frame: pd.DataFrame) -> float:
    y = frame["up"].to_numpy(float)
    d = frame["direction_sign"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(d)
    return float(((d[ok] > 0) == (y[ok] > 0.5)).mean()) if ok.any() else np.nan


# ---------------------------------------------------------------- calibration (15.2)
def _logit(x) -> np.ndarray:
    x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def _sigmoid(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float), -30, 30)))


def fit_platt(confidence, up) -> dict:
    """Two-parameter logistic fit p = sigmoid(a * logit(confidence) + b) by Newton steps."""
    c = np.asarray(confidence, float)
    y = np.asarray(up, float)
    ok = np.isfinite(c) & np.isfinite(y)
    c, y = c[ok], y[ok]
    if len(y) < 2 or y.min() == y.max():
        return {"a": 1.0, "b": 0.0, "n": len(y)}
    x = np.column_stack([_logit(c), np.ones(len(c))])
    beta = np.zeros(2)
    for _ in range(100):
        p = _sigmoid(x @ beta)
        w = np.clip(p * (1 - p), 1e-9, None)
        grad = x.T @ (y - p)
        hess = x.T @ (x * w[:, None]) + np.eye(2) * 1e-9
        step = np.linalg.solve(hess, grad)
        if not np.all(np.isfinite(step)):
            break
        beta += np.clip(step, -10, 10)
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"a": float(beta[0]), "b": float(beta[1]), "n": len(y)}


def apply_platt(confidence, a: float, b: float) -> np.ndarray:
    return _sigmoid(a * _logit(confidence) + b)


def reliability_table(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of the raw confidence: mean raw, mean calibrated, actual up rate, n."""
    d = df.dropna(subset=["confidence", "calibrated", "up"]).copy()
    if d.empty:
        return pd.DataFrame(columns=["bin", "mean_raw_confidence", "mean_calibrated_confidence",
                                     "actual_up_rate", "n"])
    d["bin"] = pd.qcut(d["confidence"], min(bins, len(d)), labels=False, duplicates="drop")
    return (d.groupby("bin")
             .agg(mean_raw_confidence=("confidence", "mean"),
                  mean_calibrated_confidence=("calibrated", "mean"),
                  actual_up_rate=("up", "mean"), n=("up", "size"))
             .reset_index())


def _plot_calibration(table: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="perfect")
    ax.plot(table["mean_raw_confidence"], table["actual_up_rate"], "o-", label="raw")
    ax.plot(table["mean_calibrated_confidence"], table["actual_up_rate"], "s-", label="calibrated")
    ax.set(xlabel="mean predicted P(up)", ylabel="actual up rate", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def calibration_part(cfg: Config, out, labels: pd.DataFrame | None) -> None:
    if labels is None:
        return
    calib = _read_plans(cfg, "agents_calib")
    if calib is None:
        return
    j = attach_outcomes(calib, labels)
    fit = j[j["direction"].astype(str).str.lower().eq("up") & j["up"].notna() & j["confidence"].notna()]
    if len(fit) < 2:
        print(f"skip calibration: agents_calib has {len(fit)} up-direction plans with an outcome")
        return
    params = fit_platt(fit["confidence"], fit["up"])
    (run_dir(cfg, "agents_calib") / "calibration.json").write_text(
        json.dumps(params, indent=2), encoding="utf-8")

    test = _read_plans(cfg, "agents_test")
    if test is None:
        print("skip calibration: agents_test plans are missing (calibration.json still written)")
        return
    t = attach_outcomes(test, labels)
    t = t[t["direction"].astype(str).str.lower().eq("up") & t["up"].notna()
          & t["confidence"].notna()].copy()
    if t.empty:
        print("skip calibration: agents_test has no up-direction plans with an outcome")
        return
    t["calibrated"] = apply_platt(t["confidence"], params["a"], params["b"])
    table = reliability_table(t)
    summary = {
        "n_fit": params["n"], "a": params["a"], "b": params["b"], "n_test": len(t),
        "brier_raw": float(((t["confidence"] - t["up"]) ** 2).mean()),
        "brier_calibrated": float(((t["calibrated"] - t["up"]) ** 2).mean()),
        "mean_confidence_raw": float(t["confidence"].mean()),
        "mean_confidence_calibrated": float(t["calibrated"].mean()),
    }
    table.to_csv(out / "calibration.csv", index=False)
    pd.DataFrame([summary]).to_csv(out / "calibration_summary.csv", index=False)
    if not table.empty:
        _plot_calibration(table, out / "calibration.png")
    print(f"calibration: {summary['n_fit']} fit plans, {summary['n_test']} test plans, "
          f"Brier {summary['brier_raw']:.4f} -> {summary['brier_calibrated']:.4f}")


# ---------------------------------------------------------------- ablation table (18.5)
def _accepted(plans: pd.DataFrame, ignore_verdict: bool = False) -> pd.DataFrame:
    take = plans["take_trade"].fillna(False).astype(bool)
    if not ignore_verdict:
        take &= plans["verdict"].eq("accept")
    return plans[take]


def _signals(plans: pd.DataFrame, run_id: str) -> pd.DataFrame:
    if plans.empty:
        return pd.DataFrame(columns=["plan_id", "symbol", "signal_date", "side", "stop_pct", "target_pct",
                                     "max_hold_days", "source", "confidence"])
    return pd.DataFrame({
        "plan_id": plans["plan_id"], "symbol": plans["symbol"],
        "signal_date": pd.to_datetime(plans["trade_date"]), "side": "long",
        "stop_pct": plans["stop_pct"], "target_pct": plans["target_pct"],
        "max_hold_days": plans["holding_days"], "source": run_id,
        "confidence": plans["confidence"],
    })


def _backtest_metrics(signals: pd.DataFrame, cfg: Config, prices: pd.DataFrame,
                      start, end) -> dict:
    empty = {"filled_trades": 0, "win_rate": np.nan, "profit_factor": np.nan, "sharpe": np.nan,
             "max_drawdown": np.nan, "total_return": np.nan}
    if signals is None or signals.empty:
        return empty
    trades, equity = run_backtest(signals, cfg, prices=prices, start=start, end=end)
    if equity is None or equity.empty:
        return {**empty, "filled_trades": int((trades["status"] == "filled").sum()) if len(trades) else 0}
    m = trading_metrics(trades, equity, capital=float(cfg["backtest"]["capital"]))
    return {"filled_trades": int(m["n_trades"]), "win_rate": m["win_rate"],
            "profit_factor": m["profit_factor"], "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"], "total_return": m["total_return"]}


def _price_only_signals(cfg: Config, days: set) -> pd.DataFrame | None:
    path = run_dir(cfg, "baseline_setups_only") / "signals.parquet"
    if not path.exists():
        print(f"skip price_only: run 'baseline_setups_only' has no signals.parquet at {path}")
        return None
    sig = pd.read_parquet(path)
    sig["signal_date"] = pd.to_datetime(sig["signal_date"])
    return sig[sig["signal_date"].isin(days)].reset_index(drop=True)


def common_days(day_sets: dict[str, set]) -> set:
    """Days every run covers; warn by name about a run that covers fewer days than the widest run."""
    widest = max(len(s) for s in day_sets.values())
    for name, s in day_sets.items():
        if len(s) < widest:
            print(f"warning: run '{name}' covers {len(s)} decision days, fewer than {widest}; "
                  f"the ablation table uses the common days only")
    return set.intersection(*day_sets.values())


def ablation_part(cfg: Config, out, labels: pd.DataFrame | None) -> None:
    if labels is None:
        return
    full = _read_plans(cfg, "agents_test")
    if full is None:
        return
    runs = {name: _read_plans(cfg, run_id) for name, run_id in ABLATIONS}
    present = {name: p for name, p in runs.items() if p is not None}
    no_critic = _read_plans(cfg, NO_CRITIC_RUN)
    if not present and no_critic is None:
        print("skip ablation: no ablation runs found (" +
              ", ".join([run_id for _, run_id in ABLATIONS] + [NO_CRITIC_RUN]) + ")")
        return
    day_sets = {"agents_test": set(full["trade_date"])}
    day_sets.update({run_id: set(runs[name]["trade_date"]) for name, run_id in ABLATIONS if name in present})
    if no_critic is not None:
        day_sets[NO_CRITIC_RUN] = set(no_critic["trade_date"])
    days = common_days(day_sets)
    full = full[full["trade_date"].isin(days)].reset_index(drop=True)
    if full.empty:
        print("skip ablation: agents_test has no plans on the common days")
        return
    present = {name: p[p["trade_date"].isin(days)].reset_index(drop=True) for name, p in present.items()}
    if no_critic is not None:
        no_critic = no_critic[no_critic["trade_date"].isin(days)].reset_index(drop=True)
    setups = _price_only_signals(cfg, days)
    prices = None
    try:
        symbols = set(full["symbol"]) | set().union(*(set(p["symbol"]) for p in present.values()))
        if no_critic is not None:
            symbols |= set(no_critic["symbol"])
        if setups is not None:
            symbols |= set(setups["symbol"])
        prices = load_prices(cfg, symbols)
        prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    except FileNotFoundError as exc:
        print(f"skip ablation: prices_adj is not available ({exc})")
        return

    start, end = min(days), max(days)
    rows = []
    full_j = attach_outcomes(full, labels)
    targets = [("full", full, False)]
    if no_critic is not None:
        targets.append(("no_critic", no_critic, False))
    else:
        targets.append(("no_critic_proxy", full, True))
        print(f"no_critic: run '{NO_CRITIC_RUN}' is missing; falling back to full plans that ignore the verdict")
    targets += [(name, p, False) for name, p in present.items()]
    for name, plans, ignore in targets:
        j = full_j if plans is full else attach_outcomes(plans, labels)
        sel = _accepted(j, ignore)
        rows.append({
            "strategy": name, "plans": len(j),
            "trades_proposed": int(j["take_trade"].fillna(False).astype(bool).sum()),
            "accepted": len(sel),
            **_backtest_metrics(_signals(sel, name), cfg, prices, start, end),
            "direction_accuracy": direction_accuracy(j),
            "mean_confidence": float(pd.to_numeric(j["confidence"], errors="coerce").mean()),
            "note": ABLATION_NOTE,
        })
    for name, run_id in ABLATIONS:              # keep the row order stable when a run is missing
        if name not in present:
            print(f"skip ablation row: run '{run_id}' is missing")

    if setups is not None and not setups.empty:
        po = pd.DataFrame({
            "plan_id": setups["plan_id"], "symbol": setups["symbol"],
            "trade_date": pd.to_datetime(setups["signal_date"]),
            "direction": "up", "take_trade": True, "verdict": np.nan,
            "confidence": setups["confidence"], "holding_days": setups["max_hold_days"],
        })
        po_j = attach_outcomes(po, labels)
        rows.append({
            "strategy": "price_only", "plans": len(setups),
            "trades_proposed": len(setups), "accepted": len(setups),
            **_backtest_metrics(setups, cfg, prices, start, end),
            "direction_accuracy": direction_accuracy(po_j),
            "mean_confidence": float(pd.to_numeric(po_j["confidence"], errors="coerce").mean()),
            "note": ABLATION_NOTE,
        })

    table = pd.DataFrame(rows, columns=["strategy", "plans", "trades_proposed", "accepted",
                                        "filled_trades", "win_rate", "profit_factor", "sharpe",
                                        "max_drawdown", "total_return", "direction_accuracy",
                                        "mean_confidence", "note"])
    table.to_csv(out / "ablation.csv", index=False)
    print(f"ablation: {len(table)} rows on {len(days)} decision days -> ablation.csv")


# ---------------------------------------------------------------- hidden-name test (18.6)
def hidden_name_part(cfg: Config, out, labels: pd.DataFrame | None) -> None:
    if labels is None:
        return
    full = _read_plans(cfg, "agents_test")
    masked = _read_plans(cfg, "abl_masked")
    if full is None or masked is None:
        return
    cols = ["symbol", "trade_date", "take_trade", "direction", "confidence", "correct"]
    a = attach_outcomes(full, labels)[cols].drop_duplicates(["symbol", "trade_date"])
    b = attach_outcomes(masked, labels)[cols].drop_duplicates(["symbol", "trade_date"])
    m = a.merge(b, on=["symbol", "trade_date"], how="inner", suffixes=("_full", "_masked"))
    if m.empty:
        print("skip hidden name: abl_masked and agents_test share no (symbol, trade_date) rows")
        return
    row = {
        "n": len(m),
        "take_trade_agreement": float((m["take_trade_full"] == m["take_trade_masked"]).mean()),
        "direction_agreement": float((m["direction_full"] == m["direction_masked"]).mean()),
        "mean_abs_confidence_diff": float((m["confidence_full"] - m["confidence_masked"]).abs().mean()),
        "masked_direction_accuracy": float(m["correct_masked"].mean()),
        "full_direction_accuracy": float(m["correct_full"].mean()),
        "note": "same (symbol, trade_date) rows; masked prompts hide company name and dates; "
                "accuracy uses each plan's own holding_days",
    }
    pd.DataFrame([row]).to_csv(out / "hidden_name.csv", index=False)
    print(f"hidden name: {row['n']} matched rows -> hidden_name.csv")


# ---------------------------------------------------------------- explanation checks (18.7)
def _evidence_obj(e: dict) -> Evidence:
    kind = e.get("kind")
    return Evidence(evidence_id=str(e.get("evidence_id", "")), symbol=str(e.get("symbol", "")),
                    kind=kind if kind in KINDS else "announcement",
                    published_at=str(e.get("published_at", "")), title=str(e.get("title", "")),
                    text=str(e.get("text", "")))


def explanation_checks(results: list[dict]) -> pd.DataFrame:
    """Per plan: evidence count, citations, valid citations, coverage, quote accuracy, critic flags."""
    recs = []
    for r in results:
        p = r.get("plan") or {}
        if not p:
            continue
        evidence = [_evidence_obj(e) for e in (r.get("evidence") or [])]
        citations = [Citation(evidence_id=str(c.get("evidence_id", "")), quote=str(c.get("quote", "")))
                     for c in (p.get("citations") or [])]
        checked = check_citations(citations, evidence)
        flags = list((r.get("verdict") or {}).get("rule_flags") or [])
        recs.append({
            "plan_id": p.get("plan_id"), "symbol": p.get("symbol"),
            "trade_date": str(p.get("trade_date")), "direction": p.get("direction"),
            "take_trade": p.get("take_trade"), "confidence": p.get("confidence"),
            "verdict": (r.get("verdict") or {}).get("verdict"),
            "n_evidence": len(evidence), "n_citations": checked["n"],
            "n_valid_citations": checked["valid"],
            "quote_accuracy": checked["valid"] / checked["n"] if checked["n"] else np.nan,
            "citation_coverage": (1.0 if checked["valid"] > 0 else 0.0) if evidence else np.nan,
            "n_critic_flags": len(flags), "critic_flags": ",".join(flags),
        })
    return pd.DataFrame(recs)


def explain_summary(checks: pd.DataFrame) -> dict:
    with_evidence = checks["n_evidence"] > 0
    total = int(checks["n_citations"].sum())
    accepted = checks["verdict"].eq("accept")
    return {
        "n_plans": len(checks),
        "n_with_evidence": int(with_evidence.sum()),
        "citation_coverage_pct": float(100 * checks.loc[with_evidence, "citation_coverage"].mean())
        if with_evidence.any() else np.nan,
        "quote_accuracy_pct": float(100 * checks["n_valid_citations"].sum() / total) if total else np.nan,
        "n_accepted": int(accepted.sum()),
        "accepted_with_flags_pct": float(100 * (checks.loc[accepted, "n_critic_flags"] > 0).mean())
        if accepted.any() else np.nan,
    }


def explanation_part(cfg: Config, out) -> None:
    path = run_dir(cfg, "agents_test") / "results.jsonl"
    if not path.exists():
        print(f"skip explanation checks: run 'agents_test' has no results.jsonl at {path}")
        return
    results = read_results(cfg, "agents_test")
    if not results:
        print("skip explanation checks: agents_test results.jsonl has no plans")
        return
    checks = explanation_checks(results)
    summary = explain_summary(checks)
    checks.to_csv(out / "explain_checks.csv", index=False)
    pd.DataFrame([summary]).to_csv(out / "explain_summary.csv", index=False)
    print(f"explanation checks: {summary['n_plans']} plans, "
          f"coverage {summary['citation_coverage_pct']:.1f}%, "
          f"quote accuracy {summary['quote_accuracy_pct']:.1f}%")


# ---------------------------------------------------------------- human rating sheet (18.8)
def sample_rating_plans(plans: pd.DataFrame, n: int = 60, seed: int = 42) -> pd.DataFrame:
    """Largest-remainder stratified sample by verdict (deterministic for a seed)."""
    if plans is None or plans.empty:
        return plans
    df = plans.copy()
    df["_stratum"] = df["verdict"].fillna("unknown").astype(str)
    if len(df) <= n:
        return df.drop(columns="_stratum").sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    counts = df.groupby("_stratum").size()
    exact = counts * n / len(df)
    alloc = np.minimum(exact.astype(int), counts)
    while alloc.sum() < n:
        room = counts - alloc
        if not (room > 0).any():
            break
        stratum = (exact - alloc).where(room > 0, -np.inf).idxmax()
        alloc[stratum] += 1
    while alloc.sum() > n:
        alloc[alloc[alloc > 0].idxmax()] -= 1
    rng = np.random.default_rng(seed)
    picks = [df[df["_stratum"] == s].iloc[rng.permutation(len(df[df["_stratum"] == s]))[:k]]
             for s, k in alloc.items()]
    out = pd.concat(picks).drop(columns="_stratum")
    return out.sort_values(["trade_date", "symbol"]).reset_index(drop=True)


def rating_sheet(plans: pd.DataFrame, results: list[dict], n: int = 60, seed: int = 42) -> pd.DataFrame:
    sampled = sample_rating_plans(plans, n, seed)
    by_plan = {(r.get("plan_id") or (r.get("plan") or {}).get("plan_id")): r for r in results}
    recs = []
    for p in sampled.itertuples(index=False):
        r = by_plan.get(p.plan_id) or {}
        plan = r.get("plan") or {}
        citations = " | ".join(f"{c.get('evidence_id')}: {c.get('quote')}"
                               for c in (plan.get("citations") or []))
        recs.append({
            "plan_id": p.plan_id, "symbol": p.symbol,
            "trade_date": str(pd.Timestamp(p.trade_date).date()), "setup": p.setup,
            "rationale": p.rationale, "citations": citations,
            "bull_thesis": (r.get("bull") or {}).get("thesis", ""),
            "bear_thesis": (r.get("bear") or {}).get("thesis", ""),
            **{f"faithfulness_{i}": "" for i in (1, 2, 3)},
            **{f"usefulness_{i}": "" for i in (1, 2, 3)},
            "notes": "",
        })
    return pd.DataFrame(recs)


def rater_agreement(sheet: pd.DataFrame) -> dict:
    """Mean pairwise Spearman and mean pairwise share within 1 point, per dimension."""
    out = {"n": len(sheet)}
    for dim in ("faithfulness", "usefulness"):
        cols = [c for c in sheet.columns if c.startswith(dim + "_")]
        rhos, agree = [], []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a = pd.to_numeric(sheet[cols[i]], errors="coerce")
                b = pd.to_numeric(sheet[cols[j]], errors="coerce")
                ok = a.notna() & b.notna()
                if ok.sum() < 2:
                    continue
                rho = a[ok].rank().corr(b[ok].rank())
                if pd.notna(rho):
                    rhos.append(float(rho))
                agree.append(float((a[ok] - b[ok]).abs().le(1).mean()))
        out[f"spearman_{dim}"] = float(np.mean(rhos)) if rhos else np.nan
        out[f"agree_within_1_{dim}"] = float(np.mean(agree)) if agree else np.nan
    return out


RUBRIC = """# Rating rubric: agent plans

Rate each plan without looking at what the stock did next. Scores are 1-5.

## Faithfulness (does the plan say what the evidence says?)
- **1** - The rationale or a citation is contradicted by the evidence, quotes text that is not in
  the cited source, or invents a fact, date or number.
- **3** - The plan uses real evidence and no clear contradiction, but some claims are unsupported,
  over-general, or only loosely connected to the cited text.
- **5** - Every factual claim in the rationale is supported by a citation that exists in the evidence,
  the quote says what the plan says it says, and the bull/bear debate does not misstate either side.

## Usefulness (would a trader act on this plan?)
- **1** - Not actionable: no clear direction, entry logic, stop/target or horizon; or the reasoning is
  generic and would fit any stock.
- **3** - Actionable but ordinary: direction, stop, target and horizon are present; the case is
  plausible but does not say why this stock now, or ignores an obvious risk.
- **5** - Clear direction, levels and horizon, a specific catalyst or setup, the main risk stated,
  and a reader could place or reject the trade from this plan alone.

Use `notes` for anything the scores miss (for example "good levels, wrong catalyst").
"""


def rating_part(cfg: Config, out) -> None:
    plans = _read_plans(cfg, "agents_test")
    if plans is None:
        return
    path = run_dir(cfg, "agents_test") / "results.jsonl"
    if not path.exists():
        print(f"skip rating sheet: run 'agents_test' has no results.jsonl at {path}")
        return
    results = read_results(cfg, "agents_test")
    if not results:
        print("skip rating sheet: agents_test results.jsonl has no plans")
        return
    sheet = rating_sheet(plans, results, n=60, seed=42)
    sheet.to_csv(out / "rating_sheet.csv", index=False)
    (out / "rating_rubric.md").write_text(RUBRIC, encoding="utf-8")
    print(f"rating sheet: {len(sheet)} plans -> rating_sheet.csv + rating_rubric.md")


# ---------------------------------------------------------------- main results table (18.4/18.9)
def main_results_part(cfg: Config, out) -> None:
    base_path = out / "baselines_test.csv"
    if not base_path.exists():
        print(f"skip main results: {base_path} is missing (run python -m src.evaluation.compare)")
        return
    metrics_path = run_dir(cfg, "agents_test") / "metrics.json"
    if not metrics_path.exists():
        print(f"skip main results: run 'agents_test' has no metrics.json at {metrics_path}")
        return
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    intervals = m.get("intervals") or {}
    sharpe_ci = intervals.get("sharpe") or [np.nan, np.nan]
    base = pd.read_csv(base_path)
    row = {
        "strategy": "agents", "n_trades": m.get("n_trades"), "win_rate": m.get("win_rate"),
        "profit_factor": m.get("profit_factor"), "sharpe": m.get("sharpe"),
        "sharpe_low": sharpe_ci[0], "sharpe_high": sharpe_ci[1],
        "max_drawdown": m.get("max_drawdown"), "cagr": m.get("cagr"),
        "total_return": m.get("total_return"), "total_costs": m.get("total_costs"),
        "threshold": np.nan,
    }
    table = pd.concat([base, pd.DataFrame([row]).reindex(columns=base.columns)], ignore_index=True)
    table.to_csv(out / "main_results.csv", index=False)
    print(f"main results: {len(table)} rows -> main_results.csv")


def equity_plot_part(cfg: Config, out) -> None:
    path = run_dir(cfg, "agents_test") / "equity.parquet"
    if not path.exists():
        print(f"skip equity curves: run 'agents_test' has no equity.parquet at {path}")
        return
    curves, missing = {}, []
    for run_id, label in EQUITY_RUNS:
        p = run_dir(cfg, run_id) / "equity.parquet"
        if not p.exists():
            missing.append(run_id)
            continue
        eq = pd.read_parquet(p)
        if eq.empty:
            missing.append(run_id)
            continue
        eq["trade_date"] = pd.to_datetime(eq["trade_date"])
        eq = eq.sort_values("trade_date")
        curves[label] = (eq["trade_date"], eq["equity"] / eq["equity"].iloc[0])
    if missing:
        print("equity curves: missing " + ", ".join(missing))
    if not curves:
        print("skip equity curves: no equity.parquet files found")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, (dates, values) in curves.items():
        ax.plot(dates, values, label=label, linewidth=1.4 if label == "agents_test" else 1.0)
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set(xlabel="date", ylabel="equity, rebased to 1")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "equity_curves.png", dpi=150)
    plt.close(fig)
    print(f"equity curves: {', '.join(curves)} -> equity_curves.png")


# ---------------------------------------------------------------- v2 rules (docs/STRATEGY_V2.md)
V2_RUNS = (("agents_test", "agents_test_v2"), ("agents_calib", "agents_calib_v2"))
V1_V2_ROWS = (("test", "agents", "v1", "agents_test"), ("test", "agents", "v2", "agents_test_v2"),
              ("test", "setups_top3", "v1", "baseline_setups_top3"),
              ("test", "setups_top3", "v2", "baseline_setups_top3_v2"),
              ("calib", "agents", "v1", "agents_calib"), ("calib", "agents", "v2", "agents_calib_v2"))
COST_RUNS = (("test", "agents", "v1", "agents_test"), ("test", "agents", "v2", "agents_test_v2"),
             ("test", "setups_top3", "v1", "baseline_setups_top3"),
             ("test", "setups_top3", "v2", "baseline_setups_top3_v2"),
             ("calib", "agents", "v1", "agents_calib"), ("calib", "agents", "v2", "agents_calib_v2"))
SIGNIFICANCE = (("agents_test", "agents v1"), ("agents_test_v2", "agents v2"))
SIGNIFICANCE_BASE = (("baseline_buy_hold", "buy_hold"), ("baseline_nifty50", "nifty50"),
                     ("baseline_arima", "arima"), ("baseline_tft", "tft"),
                     ("baseline_setups_top3", "setups_top3 v1"),
                     ("baseline_setups_top3_v2", "setups_top3 v2"))


def _read_run(cfg: Config, run_id: str):
    """(stored metrics.json, trades or None, equity) of a saved run; a missing equity gives Nones."""
    folder = run_dir(cfg, run_id)
    equity_path = folder / "equity.parquet"
    if not equity_path.exists():
        print(f"skip: run '{run_id}' has no equity.parquet")
        return None, None, None
    trades_path = folder / "trades.parquet"
    trades = pd.read_parquet(trades_path) if trades_path.exists() else None
    equity = pd.read_parquet(equity_path)
    metrics_path = folder / "metrics.json"
    stored = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return stored, trades, equity


def _sharpe_interval(cfg: Config, stored: dict, trades: pd.DataFrame, equity: pd.DataFrame) -> tuple:
    interval = (stored.get("intervals") or {}).get("sharpe")
    if interval is None and "sharpe_low" in stored:
        interval = [stored["sharpe_low"], stored["sharpe_high"]]
    if interval is None:
        interval = bootstrap_trading(trades, equity)["sharpe"]
    return tuple(interval)


def _evaluation_row(cfg: Config, window: str, strategy: str, version: str, run_id: str) -> dict | None:
    stored, trades, equity = _read_run(cfg, run_id)
    if trades is None or not (trades["status"] == "filled").any():
        return None
    m = trading_metrics(trades, equity, capital=float(cfg["backtest"]["capital"]))
    w = win_rate_test(trades)
    sharpe_low, sharpe_high = _sharpe_interval(cfg, stored, trades, equity)
    return {"window": window, "strategy": strategy, "version": version, "run": run_id,
            "n_trades": m["n_trades"], "win_rate": w["win_rate"], "win_rate_low": w["ci_low"],
            "win_rate_high": w["ci_high"], "win_rate_p": w["p_value"],
            "profit_factor": m["profit_factor"], "sharpe": m["sharpe"],
            "sharpe_low": sharpe_low, "sharpe_high": sharpe_high,
            "max_drawdown": m["max_drawdown"], "total_return": m["total_return"],
            "total_costs": m["total_costs"]}


def v2_part(cfg: Config, out) -> None:
    """Score the fixed v2 rules once on the test window (and the calibration window), then v1 vs v2."""
    feats, prices, days, start, end = compare.test_inputs(cfg)
    for source, target in V2_RUNS:
        if not (run_dir(cfg, source) / "signals.parquet").exists():
            print(f"skip v2: run '{source}' has no signals.parquet")
            continue
        m = run_v2(cfg, source, target, features=feats, prices=prices)
        print(f"{target}: {m['signals']} signals, {m['filled']} fills, win rate {m['win_rate']:.3f}, "
              f"Sharpe {m['sharpe']:.3f}")
    compare.setups_top3_v2(cfg, feats, prices, days, start, end)

    rows = [r for r in (_evaluation_row(cfg, *spec) for spec in V1_V2_ROWS) if r is not None]
    table = pd.DataFrame(rows)
    table.to_csv(out / "v1_vs_v2.csv", index=False)
    print(f"\nv1 vs v2 ({len(table)} rows) -> v1_vs_v2.csv")
    print(table.round(4).to_string(index=False))


def significance_part(cfg: Config, out) -> None:
    """Paired Sharpe difference on common days: the agents (v1 and v2) against every baseline."""
    rows = []
    for a_run, a_label in SIGNIFICANCE:
        _, _, eq_a = _read_run(cfg, a_run)
        if eq_a is None:
            continue
        for b_run, b_label in SIGNIFICANCE_BASE:
            _, _, eq_b = _read_run(cfg, b_run)
            if eq_b is None:
                continue
            got = paired_sharpe_diff(eq_a, eq_b)
            rows.append({"a": a_label, "b": b_label, **got})
    table = pd.DataFrame(rows)
    table.to_csv(out / "significance.csv", index=False)
    print(f"\npaired Sharpe difference ({len(table)} pairs) -> significance.csv")
    print(table.round(4).to_string(index=False))


def cost_sensitivity_part(cfg: Config, out) -> None:
    rows = []
    for window, strategy, version, run_id in COST_RUNS:
        _, trades, _ = _read_run(cfg, run_id)
        if trades is None or not (trades["status"] == "filled").any():
            continue
        got = cost_sensitivity(trades, cfg)
        rows.append(got["table"].assign(window=window, strategy=strategy, version=version,
                                        breakeven_multiplier=got["breakeven_multiplier"]))
    if not rows:
        print("skip cost sensitivity: no filled trades found")
        return
    table = pd.concat(rows, ignore_index=True)[["window", "strategy", "version", "multiplier", "win_rate",
                                                "profit_factor", "total_net_pnl", "total_return",
                                                "breakeven_multiplier"]]
    table.to_csv(out / "cost_sensitivity.csv", index=False)
    print(f"\ncost sensitivity ({len(table)} rows) -> cost_sensitivity.csv")
    print(table.round(4).to_string(index=False))
    _plot_cost_sensitivity(table, out / "cost_sensitivity.png")


def _plot_cost_sensitivity(table: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (window, strategy, version), g in table.groupby(["window", "strategy", "version"], sort=True):
        label = f"{strategy} {version} ({window})"
        axes[0].plot(g["multiplier"], 100 * g["win_rate"], "o-", label=label, linewidth=1.2)
        axes[1].plot(g["multiplier"], g["total_net_pnl"] / 1e5, "o-", label=label, linewidth=1.2)
    axes[0].axhline(50, color="grey", linestyle="--", linewidth=0.8)
    axes[0].set(xlabel="cost multiplier", ylabel="win rate, %", title="Win rate vs costs")
    axes[1].axhline(0, color="grey", linestyle="--", linewidth=0.8)
    axes[1].set(xlabel="cost multiplier", ylabel="total net P&L, Rs lakh", title="Net P&L vs costs")
    axes[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def critic_effect_part(cfg: Config, out, labels: pd.DataFrame | None) -> None:
    if labels is None:
        return
    rows = []
    for window, run_id in (("test", "agents_test"), ("calib", "agents_calib")):
        plans = _read_plans(cfg, run_id)
        if plans is None:
            continue
        rows.append({"window": window, "run": run_id, **critic_effect(plans, labels)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "critic_effect.csv", index=False)
    print(f"\ncritic effect ({len(table)} windows) -> critic_effect.csv")
    print(table.round(4).to_string(index=False))
    if not table.empty:
        _plot_critic_effect(table, out / "critic_effect.png")


def _plot_critic_effect(table: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(table))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - width / 2, 100 * table["mean_ret_accepted"], width, label="Critic accepted")
    ax.bar(x + width / 2, 100 * table["mean_ret_rejected"], width, label="Critic rejected")
    for i, row in table.reset_index().iterrows():
        top = max(0.0, 100 * row["mean_ret_accepted"], 100 * row["mean_ret_rejected"])
        ax.annotate(f"diff {100 * row['diff']:+.2f}%\n[{100 * row['ci_low']:+.2f}, "
                    f"{100 * row['ci_high']:+.2f}]", (i, top), ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, [f"{w} (n={a}/{r})" for w, a, r in
                      zip(table["window"], table["n_accepted"], table["n_rejected"])])
    ax.set(ylabel="mean realised plan-horizon return, %",
           title="Critic effect: accepted vs rejected plans (difference with 95% CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def model_comparison_part(cfg: Config, out, labels: pd.DataFrame | None) -> None:
    """agents_test vs agents_test_g37 on the same trade_dates from 2026-04-01, both without a monitor."""
    other = "agents_test_g37"
    if not (run_dir(cfg, other) / "plans.parquet").exists():
        print(f"\nskip model comparison: run '{other}' is missing")
        return
    full = _read_plans(cfg, "agents_test")
    g37 = _read_plans(cfg, other)
    if full is None or g37 is None:
        return
    full = full[full["trade_date"] >= pd.Timestamp("2026-04-01")]
    days = sorted(set(full["trade_date"]) & set(g37["trade_date"]))
    if not days:
        print(f"skip model comparison: agents_test and {other} share no trade_dates from 2026-04-01")
        return
    runs = {"agents_test": full[full["trade_date"].isin(days)].reset_index(drop=True),
            other: g37[g37["trade_date"].isin(days)].reset_index(drop=True)}
    symbols = set().union(*(set(p["symbol"]) for p in runs.values()))
    prices = load_prices(cfg, symbols)
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    rows = []
    for run_id, plans in runs.items():
        sel = _accepted(plans)
        j = attach_outcomes(plans, labels) if labels is not None else plans
        m = _backtest_metrics(_signals(sel, run_id), cfg, prices, days[0], days[-1])
        rows.append({
            "run": run_id, "days": len(days), "plans": len(plans),
            "take_rate": float(plans["take_trade"].fillna(False).astype(bool).mean()),
            "accept_rate": float(plans["verdict"].eq("accept").mean()),
            "direction_accuracy": direction_accuracy(j),
            "mean_confidence": float(pd.to_numeric(plans["confidence"], errors="coerce").mean()),
            "filled_trades": m["filled_trades"], "win_rate": m["win_rate"],
            "sharpe": m["sharpe"], "total_return": m["total_return"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(out / "model_comparison.csv", index=False)
    print(f"\nmodel comparison: agents_test vs {other} on {len(days)} common days -> model_comparison.csv")
    print(table.round(4).to_string(index=False))


def v1_v2_equity_plot_part(cfg: Config, out) -> None:
    runs = (("agents_test", "agents v1"), ("agents_test_v2", "agents v2"),
            ("baseline_setups_top3_v2", "setups_top3 v2"), ("baseline_buy_hold", "buy & hold"),
            ("baseline_nifty50", "Nifty 50"))
    curves, missing = {}, []
    for run_id, label in runs:
        path = run_dir(cfg, run_id) / "equity.parquet"
        if not path.exists():
            missing.append(run_id)
            continue
        eq = pd.read_parquet(path).assign(trade_date=lambda d: pd.to_datetime(d["trade_date"]))
        eq = eq.sort_values("trade_date")
        if eq.empty:
            missing.append(run_id)
            continue
        curves[label] = (eq["trade_date"], eq["equity"] / eq["equity"].iloc[0])
    if missing:
        print("v1 vs v2 equity: missing " + ", ".join(missing))
    if not curves:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, (dates, values) in curves.items():
        ax.plot(dates, values, linewidth=1.5 if "agents" in label else 1.0, label=label)
    ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax.set(xlabel="date", ylabel="equity, rebased to 1", title="Test window: strategy v1 vs v2")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "v1_v2_equity.png", dpi=150)
    plt.close(fig)
    print(f"\nv1 vs v2 equity: {', '.join(curves)} -> v1_v2_equity.png")


# ---------------------------------------------------------------- CLI
def main(cfg: Config | None = None) -> None:
    cfg = cfg or Config.load()
    out = cfg.root / EVAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    print(f"agent evaluation -> {out}")
    labels = _load_labels(cfg)
    calibration_part(cfg, out, labels)
    ablation_part(cfg, out, labels)
    hidden_name_part(cfg, out, labels)
    explanation_part(cfg, out)
    rating_part(cfg, out)
    main_results_part(cfg, out)
    v2_part(cfg, out)
    significance_part(cfg, out)
    cost_sensitivity_part(cfg, out)
    critic_effect_part(cfg, out, labels)
    model_comparison_part(cfg, out, labels)
    equity_plot_part(cfg, out)
    v1_v2_equity_plot_part(cfg, out)
    for name in ("calibration_summary", "hidden_name", "explain_summary", "ablation"):
        path = out / f"{name}.csv"
        if path.exists():
            print(f"\n{name} -> {name}.csv")
            print(pd.read_csv(path).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
