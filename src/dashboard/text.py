"""Words for the dashboard screens: friendly names, page intros and one-line takeaways.

Every sentence that quotes a number is built here from the CSV rows (or metrics.json values) at render
time, so no result is typed in by hand. No Streamlit in this module: it is plain data in, text out.
"""
from __future__ import annotations

import pandas as pd

INTRO = {
    "0 · Start here": (
        "Start here",
        "what is this system, did it work, and where do I click next?",
        ["The tiles come from `data/runs/*/metrics.json`; each is a test-window result after Indian costs.",
         "A negative total return means the strategy lost money after costs.",
         "Every number is read from a file at page load, so nothing on screen is typed in by hand.",
         "If a panel says a file is missing, the command that creates it is printed with it."],
    ),
    "1 · Run the desk": (
        "Run the desk",
        "how does the desk turn one day's setups into a trade plan, and what does it cost?",
        ["Step 1 lists the setups the Planner sees. It calls no model and costs nothing.",
         "Step 2 runs the agents for real. The seven steps appear one by one as they finish.",
         "A day already run by an earlier agent run replays from the LLM cache and costs ₹0.",
         "Each card is one stock the desk analysed: its plan, the Critic's verdict and the evidence."],
    ),
    "2 · Results": (
        "Results",
        "did the agents make money after Indian trading costs, against the baselines?",
        ["Every curve is rebased to 1.0 on the first test day, so the lines start together.",
         "The default lines are the agents, buy and hold, the Nifty 50, ARIMA and the price-only rule.",
         "A Sharpe interval that spans 0 means the difference cannot be told from chance.",
         "Strategy v2 was fixed before scoring; v1 and v2 are compared on the same window."],
    ),
    "3 · Explain a plan": (
        "Explain a plan",
        "why did the desk take this trade, and on which evidence?",
        ["The card at the top repeats the plan exactly as the backtester received it.",
         "The cards below follow the debate in order: retrieval, bull, bear, rebuttals, forecast, critique.",
         "Each claim links to an evidence id; the evidence list gives the source text and its publish time.",
         "The chart shows what the price did around the plan date; the price may not have been used by the agents."],
    ),
    "4 · Trade journal": (
        "Trade journal",
        "what did every trade do, including costs and the reason it closed?",
        ["One row is one filled trade, entry price to exit price, after Indian costs.",
         "A stop means the low touched the stop level; a gap means the day opened through it.",
         "Net P&L subtracts brokerage, taxes and slippage; gross P&L does not.",
         "Filter by exit reason to see what ends trades in this system."],
    ),
    "5 · Evaluation": (
        "Evaluation",
        "which component matters, and how robust is the result?",
        ["Each section states its question, shows the table from `report/figures/eval/`, then one sentence.",
         "Ablation removes one part at a time; the price-only row has no agents at all.",
         "Intervals come from a bootstrap over days: wide intervals mean a short test window.",
         "The v3 rule search is shown for transparency; a failed confirmation is reported, not hidden."],
    ),
    "6 · Data status": (
        "Data status",
        "is the data complete, and what does it not cover?",
        ["The tracker table counts every planned download by source and status.",
         "The lake table gives rows and the covered date range per table.",
         "`blocked` or `failed` rows mark a real hole in the history the agents can read.",
         "The known gaps below say what the system deliberately does not have."],
    ),
}


# ---------------------------------------------------------------- friendly names
LABELS = {
    "agents_test": "Agents, test window (Jul 2025 – Nov 2026)",
    "agents_calib": "Agents, calibration window (Feb – Jun 2025)",
    "agents_test_v2": "Agents, v2 rules (test)",
    "agents_calib_v2": "Agents v2, calibration window (Feb – Jun 2025)",
    "agents_test_g37": "Agents, Gemini 3.7 Flash (Apr – Nov 2026)",
    "dashboard_live": "Live runs (this dashboard)",
    "baseline_buy_hold": "Buy and hold (equal weight)",
    "baseline_nifty50": "Nifty 50",
    "baseline_arima": "ARIMA",
    "baseline_lstm": "LSTM",
    "baseline_tft": "TFT",
    "baseline_ma_crossover": "Moving-average crossover",
    "baseline_base_rate": "Base rate",
    "baseline_setups_only": "Price-only setups, v1 rules",
    "baseline_setups_top3": "Price-only setups top-3, v1 rules",
    "baseline_setups_top3_v2": "Price-only setups, v2 rules",
    "agents": "Agents",
    "agents v1": "Agents v1",
    "agents v2": "Agents v2",
    "setups_top3 v1": "Price-only setups top-3, v1 rules",
    "setups_top3 v2": "Price-only setups, v2 rules",
    "price_only": "Price-only setups",
    "full": "Full desk",
    "no_critic": "Without the Critic",
    "no_evidence": "Without evidence",
    "no_memory": "Without event memory",
    "single_analyst": "One analyst (no debate)",
    "masked": "Hidden names (masked)",
    "test": "Test window",
    "calib": "Calibration window",
    "buy_hold": "Buy and hold (equal weight)",
    "nifty50": "Nifty 50",
    "arima": "ARIMA",
    "lstm": "LSTM",
    "tft": "TFT",
    "ma_crossover": "Moving-average crossover",
    "base_rate": "Base rate",
    "setups_only": "Price-only setups, v1 rules",
    "setups_top3": "Price-only setups top-3, v1 rules",
    "setups_top3_v2": "Price-only setups, v2 rules",
}


COLUMNS = {
    "strategy": "Strategy", "version": "Version", "window": "Window", "run": "Run",
    "n_trades": "Trades", "trades": "Trades", "filled_trades": "Filled", "plans": "Plans",
    "trades_proposed": "Proposed", "accepted": "Accepted", "signals": "Signals", "filled": "Filled",
    "win_rate": "Win rate", "win_rate_low": "Win rate low", "win_rate_high": "Win rate high",
    "profit_factor": "Profit factor", "sharpe": "Sharpe", "sharpe_low": "Sharpe low",
    "sharpe_high": "Sharpe high", "max_drawdown": "Max drawdown", "cagr": "CAGR",
    "total_return": "Total return", "total_costs": "Costs (INR)", "total_net_pnl": "Net P&L (INR)",
    "threshold": "Threshold", "note": "Note",
    "a": "A", "b": "B", "n_days": "Days", "sharpe_a": "Sharpe A", "sharpe_b": "Sharpe B",
    "diff": "Difference", "ci_low": "95% low", "ci_high": "95% high", "share_a_gt_b": "Share A > B",
    "n_accepted": "Accepted", "n_rejected": "Rejected", "mean_ret_accepted": "Mean return, accepted",
    "mean_ret": "Mean net return",
    "mean_ret_rejected": "Mean return, rejected", "up_rate_accepted": "Up rate, accepted",
    "up_rate_rejected": "Up rate, rejected", "multiplier": "Cost multiplier",
    "breakeven_multiplier": "Break-even multiplier",
    "model": "Model", "horizon_days": "Horizon (days)", "n": "Rows", "accuracy": "Accuracy",
    "f1_up": "F1 (up)", "actual_up": "Actual up", "predicted_up": "Predicted up", "brier": "Brier",
    "log_loss": "Log loss", "n_vol": "Rows with vol", "vol_mae": "Vol MAE", "vol_rmse": "Vol RMSE",
    "accuracy_low": "Accuracy low", "accuracy_high": "Accuracy high",
    "n_fit": "Fit rows", "a_cal": "a", "b_cal": "b", "n_test": "Test rows",
    "brier_raw": "Brier, raw", "brier_calibrated": "Brier, calibrated",
    "mean_confidence_raw": "Mean confidence, raw",
    "mean_confidence_calibrated": "Mean confidence, calibrated",
    "take_trade_agreement": "Same take/reject", "direction_agreement": "Same direction",
    "mean_abs_confidence_diff": "Mean confidence gap",
    "masked_direction_accuracy": "Accuracy, names hidden", "full_direction_accuracy": "Accuracy, names shown",
    "n_plans": "Plans", "n_with_evidence": "Plans with evidence",
    "citation_coverage_pct": "Citation coverage", "quote_accuracy_pct": "Quote accuracy",
    "accepted_with_flags_pct": "Accepted with a flag",
    "days": "Days", "take_rate": "Take rate", "accept_rate": "Accept rate",
    "direction_accuracy": "Direction accuracy", "mean_confidence": "Mean confidence",
    "train_rank": "Train rank", "rule": "Rule", "setups": "Setups", "setup_names": "Setup names",
    "regime": "Regime", "stop_atr": "Stop (ATR)", "target_atr": "Target (ATR)",
    "hold_days": "Hold (days)", "source": "Source", "passed": "Passed",
    "entry_date": "Entry", "exit_date": "Exit", "entry_price": "Entry price",
    "exit_price": "Exit price", "exit_reason": "Exit reason", "qty": "Qty",
    "net_pnl": "Net P&L (INR)", "ret_net": "Net return", "hold_days_actual": "Held (days)",
    "mean_hold_days": "Mean hold (days)", "total_net_pnl_sum": "Net P&L (INR)", "status": "Status",
    "table": "Table", "rows": "Rows", "date_column": "Date column", "min_date": "From",
    "max_date": "To", "calls": "Calls", "in_tok": "Input tokens", "out_tok": "Output tokens",
    "cost_usd": "Cost (USD)", "agent": "Agent",
}

PCT_COLUMNS = {
    "win_rate", "win_rate_low", "win_rate_high", "max_drawdown", "cagr", "total_return", "take_rate",
    "accept_rate", "direction_accuracy", "mean_confidence", "share_a_gt_b", "exposure",
    "mean_ret_accepted", "mean_ret_rejected", "up_rate_accepted", "up_rate_rejected",
    "actual_up", "predicted_up", "mean_confidence_raw", "mean_confidence_calibrated",
    "take_trade_agreement", "direction_agreement",
    "masked_direction_accuracy", "full_direction_accuracy", "ret_net", "accuracy",
    "mean_ret",
}

# These columns already hold percent units (73.8, not 0.738), so they must not be scaled again.
UNIT_PCT_COLUMNS = {"citation_coverage_pct", "quote_accuracy_pct", "accepted_with_flags_pct"}

MONEY_COLUMNS = {"net_pnl", "total_net_pnl", "total_costs", "gross_pnl", "costs"}
TWO_DP_COLUMNS = {"profit_factor", "sharpe", "sharpe_a", "sharpe_b"}
ONE_DP_COLUMNS = {"mean_hold_days", "hold_days", "avg_hold_days", "mean_abs_confidence_diff"}


def label(name: str) -> str:
    """Friendly name for a run id or a strategy name in the CSVs."""
    name = str(name)
    if name in LABELS:
        return LABELS[name]
    if name.startswith("abl_"):
        return f"Ablation: {name[4:].replace('_', ' ')}"
    name = name.removeprefix("baseline_")
    return LABELS.get(name) or name.replace("_", " ")


def plan_label(row) -> str:
    """'2025-10-29 · BHARTIARTL · breakout · accept' for a plan picker."""
    date = pd.Timestamp(row.get("trade_date")).strftime("%Y-%m-%d") if row.get("trade_date") else "—"
    parts = [date, str(row.get("symbol") or "—"), str(row.get("setup") or "—").replace("_", " "),
             str(row.get("verdict") or "no verdict")]
    return " · ".join(parts)


# ---------------------------------------------------------------- number text
def pct(x, digits: int = 1, dash: str = "—") -> str:
    try:
        if x is None or pd.isna(x):
            return dash
        return f"{float(x):.{digits}%}"
    except (TypeError, ValueError):
        return dash


def num(x, digits: int = 2, dash: str = "—") -> str:
    try:
        if x is None or pd.isna(x):
            return dash
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return dash


def money(x, digits: int = 0, dash: str = "—") -> str:
    try:
        if x is None or pd.isna(x):
            return dash
        value = float(x)
        sign = "-" if value < 0 else ""
        return f"{sign}₹{abs(value):,.{digits}f}"
    except (TypeError, ValueError):
        return dash



def _row(df: pd.DataFrame | None, **where) -> dict | None:
    """First row of df where every column equals its value; None when the table or the row is missing."""
    if df is None or df.empty or not set(where) <= set(df.columns):
        return None
    mask = pd.Series(True, index=df.index)
    for column, value in where.items():
        mask &= df[column].astype(str) == str(value)
    hits = df[mask]
    return None if hits.empty else hits.iloc[0].to_dict()


# ---------------------------------------------------------------- one-line takeaways
def results_takeaway(main: pd.DataFrame | None, sig: pd.DataFrame | None) -> str | None:
    agents = _row(main, strategy="agents")
    if agents is None:
        return None
    parts = [(f"The agents made {pct(agents['total_return'])} after Indian costs over "
              f"{num(agents['n_trades'], 0)} trades")]
    hold = _row(main, strategy="buy_hold")
    if hold is not None:
        parts.append(f"buy and hold made {pct(hold['total_return'])}")
    nifty = _row(main, strategy="nifty50")
    if nifty is not None:
        parts.append(f"the Nifty 50 made {pct(nifty['total_return'])}")
    text = ", ".join(parts) + "."
    gap = _row(sig, a="agents v1", b="buy_hold")
    if gap is not None:
        text += (f" The Sharpe gap to buy and hold is {num(gap['diff'])} "
                 f"(95% CI {num(gap['ci_low'])} to {num(gap['ci_high'])}).")
    return text


def version_takeaway(v1v2: pd.DataFrame | None) -> str | None:
    """v2 rules against v1 on the same test window, from v1_vs_v2.csv."""
    v1 = _row(v1v2, window="test", strategy="agents", version="v1")
    v2 = _row(v1v2, window="test", strategy="agents", version="v2")
    if v1 is None or v2 is None:
        return None
    return (f"On the same test window v1 made {pct(v1['total_return'])} over {num(v1['n_trades'], 0)} trades "
            f"and v2 made {pct(v2['total_return'])} over {num(v2['n_trades'], 0)}; win rate "
            f"{pct(v1['win_rate'])} against {pct(v2['win_rate'])}.")



def direction_takeaway(df: pd.DataFrame | None) -> str | None:
    if df is None or df.empty or not {"model", "horizon_days", "accuracy"} <= set(df.columns):
        return None
    best = df.loc[df["accuracy"].idxmax()]
    one = df[df["horizon_days"].astype(str).isin(["1", "1.0"])]
    text = (f"Best accuracy is {pct(best['accuracy'])}, for {label(best['model'])} at a "
            f"{num(best['horizon_days'], 0)}-day horizon")
    if not one.empty:
        text += (f"; at 1 day the models run from {pct(one['accuracy'].min())} "
                 f"to {pct(one['accuracy'].max())}")
    accuracy = pd.to_numeric(df["accuracy"], errors="coerce").dropna()
    if len(accuracy) and ((accuracy >= 0.45) & (accuracy <= 0.55)).all():
        return text + ", so every model is close to a coin toss."
    return text + "."


ABLATION_WINDOW = "1 Jul – 31 Oct 2025"     # the sample the ablation runs cover (report/REPORT.md, ablation section)


def ablation_takeaway(df: pd.DataFrame | None) -> str | None:
    full = _row(df, strategy="full")
    if full is None:
        return None
    plans = full.get("plans")
    sample = f"{num(plans, 0)} plans" if plans is not None and not pd.isna(plans) else "every plan"
    text = (f"This ablation covers {sample} from {ABLATION_WINDOW}, all on the same days, so the full desk row "
            f"here ({pct(full['total_return'])}, win rate {pct(full['win_rate'])}) is narrower than the full "
            f"test-window result on Results.")
    note = str(full.get("note") or "").strip().rstrip(".")
    if note:
        text += f" Note: {note}."
    if {"strategy", "sharpe", "total_return"} <= set(df.columns):
        others = df[~df["strategy"].astype(str).isin(["full", "price_only"])].dropna(subset=["sharpe"])
        if not others.empty:
            row = others.loc[others["sharpe"].astype(float).idxmin()].to_dict()
            text += (f" The worst variant is {label(row['strategy']).lower()}: total return "
                     f"{pct(row['total_return'])}, Sharpe {num(row['sharpe'])}.")
    return text


def critic_takeaway(df: pd.DataFrame | None) -> str | None:
    row = _row(df, window="test", run="agents_test") or _row(df, run="agents_test")
    if row is None:
        return None
    return (f"On the test window the Critic accepted {num(row['n_accepted'], 0)} plans and rejected "
            f"{num(row['n_rejected'], 0)}; accepted plans returned {pct(row['mean_ret_accepted'])} on average "
            f"against {pct(row['mean_ret_rejected'])} for the rejected ones "
            f"(difference {pct(row['diff'])}, 95% CI {pct(row['ci_low'])} to {pct(row['ci_high'])}).")


def cost_takeaway(df: pd.DataFrame | None) -> str | None:
    zero = _row(df, window="test", strategy="agents", version="v1", multiplier=0.0)
    one = _row(df, window="test", strategy="agents", version="v1", multiplier=1.0)
    if zero is None or one is None:
        return None
    return (f"With no costs at all agents v1 would have returned {pct(zero['total_return'])}; at the modelled "
            f"Indian costs (1×) the return is {pct(one['total_return'])}. Costs account for the gap between "
            f"the two.")


def calibration_takeaway(summary: pd.DataFrame | None) -> str | None:
    row = None if summary is None or summary.empty else summary.iloc[0].to_dict()
    if row is None:
        return None
    return (f"Mean confidence was {pct(row['mean_confidence_raw'])} and the calibrated figure is "
            f"{pct(row['mean_confidence_calibrated'])}; the Brier score improves from "
            f"{num(row['brier_raw'], 3)} to {num(row['brier_calibrated'], 3)}.")


def hidden_takeaway(df: pd.DataFrame | None) -> str | None:
    row = None if df is None or df.empty else df.iloc[0].to_dict()
    if row is None:
        return None
    return (f"With the company name and dates hidden the desk keeps the same take/reject call on "
            f"{pct(row['take_trade_agreement'])} of plans and the same direction on "
            f"{pct(row['direction_agreement'])}; direction accuracy is {pct(row['masked_direction_accuracy'])} "
            f"hidden against {pct(row['full_direction_accuracy'])} shown.")


def explain_takeaway(df: pd.DataFrame | None) -> str | None:
    row = None if df is None or df.empty else df.iloc[0].to_dict()
    if row is None:
        return None
    return (f"{num(row['n_plans'], 0)} plans, {num(row['n_with_evidence'], 0)} with evidence; "
            f"{num(row['citation_coverage_pct'], 1)}% of plans cite their evidence, quotes exact in {num(row['quote_accuracy_pct'], 1)}%, "
            f"and {num(row['accepted_with_flags_pct'], 1)}% of accepted plans still carry a Critic flag.")


def rule_takeaway(search: pd.DataFrame | None, confirm: pd.DataFrame | None) -> str | None:
    if search is None or search.empty:
        return None
    best = search.sort_values("train_rank").iloc[0].to_dict()
    text = (f"The best rule on 2016–2022 is {best['rule']}: {num(best['n_trades'], 0)} trades, win rate "
            f"{pct(best['win_rate'])}, Sharpe {num(best['sharpe'])}.")
    if confirm is not None and not confirm.empty and {"rule", "window", "passed"} <= set(confirm.columns):
        later = confirm[(confirm["rule"] == best["rule"]) & (confirm["window"].astype(str).str.startswith("calib"))]
        if not later.empty:
            row = later.iloc[0].to_dict()
            verdict = "passed" if str(row["passed"]).lower() == "true" else "failed"
            text += (f" On the {row['window']} check it returned {pct(row['total_return'])} and {verdict}.")
    return text


def model_takeaway(df: pd.DataFrame | None) -> str | None:
    if df is None or len(df) < 2 or "run" not in df.columns:
        return None
    a, b = df.iloc[0].to_dict(), df.iloc[1].to_dict()
    return (f"On the same {num(a['plans'], 0)} plans {label(a['run'])} has a win rate of {pct(a['win_rate'])} "
            f"and Sharpe {num(a['sharpe'])}, against {pct(b['win_rate'])} and {num(b['sharpe'])} for "
            f"{label(b['run']).lower()}.")


def gaps(main: pd.DataFrame | None, sig: pd.DataFrame | None) -> list[str]:
    """Known gaps, with the numbers that back them read from main_results.csv and significance.csv."""
    out = []
    agents, hold = _row(main, strategy="agents"), _row(main, strategy="buy_hold")
    if agents is not None and hold is not None:
        agents_ret, hold_ret = float(agents["total_return"]), float(hold["total_return"])
        verdict = "do not beat" if agents_ret < hold_ret else "beat"
        text = (f"The agents {verdict} buy and hold after costs: {pct(agents_ret)} against "
                f"{pct(hold_ret)} on the same window")
        gap = _row(sig, a="agents v1", b="buy_hold")
        if gap is not None:
            text += f", a Sharpe gap of {num(gap['diff'])} (95% CI {num(gap['ci_low'])} to {num(gap['ci_high'])})"
        out.append(text + ".")
    out.append("No news history: GDELT is not collected, so the desk reads exchange announcements only.")
    out.append("No FII/DII flow history, and results announcements carry dates but not the figures.")
    out.append("Survivorship bias: the universe is the current Nifty 50 list, applied to the whole history.")
    out.append("The test window is about 16 months, so the bootstrap intervals are wide.")
    return out


# ---------------------------------------------------------------- table display
def friendly(df: pd.DataFrame | None,
             labels: tuple[str, ...] = ("strategy", "run", "a", "b")) -> pd.DataFrame | None:
    """Copy of the table with friendly column names, friendly run names, percentages and rupees."""
    if df is None:
        return None
    out = df.copy()
    for column in out.columns:
        if column in PCT_COLUMNS and pd.api.types.is_numeric_dtype(out[column]):
            out[column] = [pct(v) for v in out[column]]
        elif column in UNIT_PCT_COLUMNS and pd.api.types.is_numeric_dtype(out[column]):
            out[column] = [f"{num(v, 1)}%" for v in out[column]]
        elif column in MONEY_COLUMNS and pd.api.types.is_numeric_dtype(out[column]):
            out[column] = [money(v) for v in out[column]]
        elif column in TWO_DP_COLUMNS and pd.api.types.is_numeric_dtype(out[column]):
            out[column] = [num(v) for v in out[column]]
        elif column in ONE_DP_COLUMNS and pd.api.types.is_numeric_dtype(out[column]):
            out[column] = [num(v, 1) for v in out[column]]
    out = out.rename(columns=COLUMNS)
    for column in labels:
        col = COLUMNS.get(column, column)
        if col in out.columns:
            out[col] = [label(v) if isinstance(v, str) else v for v in out[col]]
    return out
