"""Streamlit dashboard (tasks 19.1-19.9).

    streamlit run src/dashboard/app.py

The pages read `data/` and `report/figures/`: nothing here writes a result. The one exception is
"Run the desk", which can run a day through the agents and so can spend LLM money; every other page
only reads. Numbers on screen come from metrics.json and report/figures/eval/*.csv.
"""
from __future__ import annotations

import json
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import data as D
from src.dashboard import run_desk as R
from src.dashboard import text as T

IST = "Asia/Kolkata"
AGENT_ORDER = ["planner", "retriever", "bull", "bear", "forecaster", "critic", "exit_monitor"]
WORKED_EXAMPLE = "2025-10-29-BHARTIARTL"     # the report's worked example, the default plan to explain

PAGES = ["0 · Start here", "1 · Run the desk", "2 · Results", "3 · Explain a plan", "4 · Trade journal",
         "5 · Evaluation", "6 · Data status"]

st.set_page_config(page_title="Swing Intel dashboard", layout="wide")

NO_RUNS = ("No agent runs yet. Create one:\n\n"
           "`python -m src.run range --window test --run-id agents_test`")


# ---------------------------------------------------------------- small helpers
def _f(x, spec: str = ".2f", dash: str = "—") -> str:
    try:
        if x is None or pd.isna(x):
            return dash
        return format(float(x), spec)
    except (TypeError, ValueError):
        return dash


def _pct(x) -> str:
    return _f(x, ".1%")


def _s(x, dash: str = "—") -> str:
    if x is None or isinstance(x, (list, dict)):
        return dash if x is None else str(x)
    try:
        if pd.isna(x):
            return dash
    except (TypeError, ValueError):
        pass
    return str(x)


def _day(x) -> str:
    try:
        ts = pd.Timestamp(x)
        return "—" if pd.isna(ts) else ts.strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return "—"


def _when(ts) -> str:
    try:
        return pd.Timestamp(float(ts), unit="s", tz="UTC").tz_convert(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    except (TypeError, ValueError):
        return "—"


def _tiles(items: list[tuple[str, str]]) -> None:
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def _interval(metrics: dict, name: str):
    """(low, high) from src/run.py's `intervals` dict or a baseline's `<name>_low`/`<name>_high` keys."""
    pair = (metrics.get("intervals") or {}).get(name)
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        return pair
    low, high = metrics.get(f"{name}_low"), metrics.get(f"{name}_high")
    return (low, high) if low is not None and high is not None else None


def _runs_with(filename: str) -> list[str]:
    return [r for r in D.run_names("agent") + D.run_names("baseline")
            if (D.run_path(r) / filename).exists()]


def _default_index(options: list[str], default: str) -> int:
    return options.index(default) if default in options else 0


def _date_range(df: pd.DataFrame, column: str, key: str, default_days: int | None = None):
    dates = pd.to_datetime(df[column]).dropna()
    full_lo, full_hi = dates.min().date(), dates.max().date()
    lo = full_lo
    if default_days and (full_hi - full_lo).days > default_days:
        lo = (pd.Timestamp(full_hi) - pd.Timedelta(days=default_days)).date()
    raw = st.date_input("Date range", value=(lo, full_hi), min_value=full_lo, max_value=full_hi, key=key)
    if isinstance(raw, (tuple, list)):
        return pd.Timestamp(raw[0]), pd.Timestamp(raw[-1])
    return pd.Timestamp(raw), pd.Timestamp(raw)


def _intro(page: str) -> None:
    title, question, bullets = T.INTRO[page]
    st.header(title)
    st.markdown(f"**This page answers:** {question}")
    with st.expander("How to read this page"):
        for bullet in bullets:
            st.markdown(f"- {bullet}")


def _metrics(run_id: str) -> dict | None:
    return D.read_json(D.run_path(run_id) / "metrics.json")


def _goto_explain(run_id: str, plan_id: str) -> None:
    st.session_state["explain_run"] = run_id
    st.session_state["explain_plan"] = plan_id
    st.session_state["nav_page"] = "3 · Explain a plan"


def _as_json(value):
    if value is None:
        return "(empty)"
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return str(value)


def _meta_line(meta: dict | None) -> str:
    meta = meta if isinstance(meta, dict) else {}
    if not meta:
        return "no model call"
    cached = {True: "cached, ₹0", False: "new call"}.get(meta.get("cached"), "—")
    return (f"model {_s(meta.get('model'))} · {cached} · ${_f(meta.get('cost_usd'), '.6f')} · "
            f"{_s(meta.get('in_tok'))} in / {_s(meta.get('out_tok'))} out tokens")


# ---------------------------------------------------------------- 0. start here
def page_start() -> None:
    _intro("0 · Start here")
    st.markdown(
        "Seven agents — Planner, Retriever, Bull, Bear, Forecaster, Critic and Exit Monitor — turn one day's "
        "setups into an explainable 3–10 day swing-trade plan for a Nifty 50 stock. They read only what was "
        "public before 08:30 IST on the trade day, so no future information can reach a decision. Every plan "
        "is backtested with Indian trading costs and compared with ARIMA, LSTM, TFT and simple baselines."
    )

    agents = _metrics("agents_test")
    hold = _metrics("baseline_buy_hold")
    v2 = _metrics("agents_test_v2")
    if agents is None:
        st.info("No `metrics.json` for `agents_test` yet. Run the backtest:\n\n"
                "`python -m src.run backtest --run-id agents_test`")
    else:
        _tiles([("Agents test trades", _s(agents.get("n_trades"))),
                ("Win rate", _pct(agents.get("win_rate"))),
                ("Sharpe", _f(agents.get("sharpe"))),
                ("Total return, after costs", _pct(agents.get("total_return")))])
        _tiles([("Buy and hold total return", _pct((hold or {}).get("total_return"))),
                ("v2 rules win rate", _pct((v2 or {}).get("win_rate"))),
                ("Plans analysed", _s(agents.get("plans"))),
                ("Holding days, average", _f(agents.get("avg_hold_days"), ".1f"))])

    st.subheader("How it is built")
    left, right = st.columns(2)
    architecture = D.figure("architecture")
    graph = D.figure("agent_graph")
    with left:
        if architecture is not None:
            st.image(str(architecture), caption="Pipeline: data lake to features, agents, backtest and report.")
        else:
            st.info("`report/figures/architecture.png` is missing.")
    with right:
        if graph is not None:
            st.image(str(graph), caption="One day: Planner picks stocks, each stock goes round the debate.")
        else:
            st.info("`report/figures/agent_graph.png` is missing.")

    st.subheader("Where to go")
    st.dataframe(pd.DataFrame([
        ("Did the agents make money after costs?", "2 · Results"),
        ("Which component matters?", "5 · Evaluation"),
        ("What did every trade do?", "4 · Trade journal"),
        ("Why did the desk take this trade?", "3 · Explain a plan"),
        ("Watch the agents work on a day", "1 · Run the desk"),
        ("Is the data complete?", "6 · Data status"),
    ], columns=["Question", "Page"]), hide_index=True)

    st.subheader("Known gaps")
    for line in T.gaps(D.eval_csv("main_results"), D.eval_csv("significance")):
        st.markdown(f"- {line}")


# ---------------------------------------------------------------- 1. run the desk
@st.cache_resource(show_spinner="Opening the desk…")
def _desk(offline: bool):
    from src.agents.desk import Desk

    folder = R.run_folder(D.CFG)
    folder.mkdir(parents=True, exist_ok=True)
    return Desk(D.CFG, folder, R.LIVE_ID, offline=offline)


def _plan_card(p: dict, run_id: str, key: str) -> None:
    st.markdown(f"#### {_s(p.get('symbol'))} · {_s(p.get('setup')).replace('_', ' ')} · "
                f"{_s(p.get('direction'))} · confidence {_f(p.get('confidence'))}")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Take trade:** {'yes' if p.get('take_trade') else 'no'}  \n"
                    f"**Holding days:** {_s(p.get('holding_days'))}  \n"
                    f"**Stop:** {_pct(p.get('stop_pct'))} · **Target:** {_pct(p.get('target_pct'))}  \n"
                    f"**Reward:risk:** {_f(p.get('reward_risk'))} · **Reference price:** {_f(p.get('ref_price'))}")
    with right:
        st.markdown(f"**Critic verdict:** {_s(p.get('verdict'))}  \n"
                    f"**Rule flags:** {_s(p.get('rule_flags') or None, 'none')}  \n"
                    f"**Reasons:** {_s(p.get('critic_reasons') or None, 'none')}  \n"
                    f"**Citations:** {_s(p.get('n_citations'))} · **Evidence items:** {_s(p.get('n_evidence'))}")
    st.markdown(f"**Rationale:** {_s(p.get('rationale'))}")
    if p.get("plan_id"):
        st.button("Explain this plan", key=key, on_click=_goto_explain,
                  args=(run_id, str(p.get("plan_id"))))


def page_run() -> None:
    _intro("1 · Run the desk")
    days = R.feature_days(D.CFG)
    if days.empty:
        st.info("No feature rows yet. Build them first:\n\n`python -m src.models prepare`")
        return

    options = [str(d.date()) for d in days]
    first = R.min_date(D.CFG)
    day = st.selectbox("Trading day", options, index=_default_index(options, "2025-10-29"),
                       help=f"Only trading days that have features, from {first} to the last feature date.")
    folder = R.run_folder(D.CFG)
    cached = R.is_cached(D.CFG, day)
    offline = not R.key_available()

    usage = R.spend(D.CFG)
    _tiles([("This day", R.cost_note(cached)),
            ("LLM spent", f"₹{float(usage.get('spent_inr') or 0):,.2f}"),
            ("Budget", f"₹{float(usage.get('budget_inr') or 0):,.0f}")])
    st.caption(f"Dates before {first} are blocked: the prompts would sit inside the models' training data. "
               "A day already run by `agents_test`, `agents_calib` or this dashboard replays from the cache for free.")
    if offline:
        st.warning("No Vertex key on this machine (`GOOGLE_APPLICATION_CREDENTIALS` is unset or missing). "
                   "Only days that are already cached can run.")

    step1, step2 = st.columns(2)
    if step1.button("Step 1 · Find setups", type="primary", key="find_setups"):
        st.session_state.pop("cand", None)
        with st.spinner("Reading the day's features…"):
            try:
                st.session_state["cand"] = R.candidates_table(_desk(offline), day)
                st.session_state["cand_day"] = day
            except Exception as exc:  # noqa: BLE001  show it on the page
                st.error(f"Could not list setups: {exc}")

    if step2.button("Step 2 · Run agents", key="run_agents", disabled=R.run_is_live(day)):
        try:
            R.run_day_in_background(_desk(offline), day, folder, on_done=_collect)
        except Exception as exc:  # noqa: BLE001
            R.record_status(day, "error", f"Could not start the run: {exc}")

    state = R.run_state(day)
    if state is not None and R.run_is_live(day):
        box = st.empty()
        while R.run_is_live(day):
            box.markdown(R.progress_markdown(R.live_steps(folder, day, state.get("started"))))
            time.sleep(1)
        box.markdown(R.progress_markdown(R.live_steps(folder, day, state.get("started"))))

    state = R.run_state(day)
    if state is not None and state.get("status") != "running":
        if state.get("status") == "done":
            st.success(f"Done: {state.get('rows', 0)} rows written for {day}.")
        elif state.get("status") == "offline":
            st.warning(state.get("message"))
        else:
            st.error(state.get("message") or "The run failed.")

    table = st.session_state.get("cand")
    if table is not None and st.session_state.get("cand_day") == day:
        st.subheader(f"Setups on {day}")
        if table.empty:
            st.info("No stock had a setup on this day, so the desk has nothing to analyse.")
        else:
            st.dataframe(table, hide_index=True, column_config={
                "20-day return": st.column_config.NumberColumn(format="percent"),
                "RSI": st.column_config.NumberColumn(format="%.0f"),
                "vs Nifty (20d)": st.column_config.NumberColumn(format="percent"),
            })

    plans = D.read_parquet(folder / "plans.parquet")
    if plans is not None and not plans.empty:
        today = plans[pd.to_datetime(plans["trade_date"]) == pd.Timestamp(day)]
        if not today.empty:
            st.subheader(f"Plans for {day}" if state is not None else f"Saved plans for {day}")
            for i, p in enumerate(today.to_dict("records")):
                with st.container(border=True):
                    _plan_card(p, R.LIVE_ID, key=f"live_plan_{i}")

    if state is not None and state.get("status") != "running" and not state.get("refreshed"):
        state["refreshed"] = True       # one rerun, so the LLM spend tile shows what the run cost
        st.rerun()


def _collect() -> None:
    from src.run import collect

    collect(D.CFG, R.LIVE_ID)


# ---------------------------------------------------------------- 2. results
DEFAULT_LINES = ["agents_test_v2", "baseline_buy_hold", "baseline_nifty50", "baseline_arima",
                 "baseline_setups_top3_v2"]


def _equity_chart(run_id: str, curves: dict[str, pd.DataFrame], shown: list[str]) -> None:
    fig = go.Figure()
    base_frame = curves.get(run_id)
    start = pd.to_datetime(base_frame["trade_date"]).min() if base_frame is not None else None
    plotted = 0
    for name in shown:
        frame = curves.get(name)
        if frame is None or frame.empty or not {"trade_date", "equity"} <= set(frame.columns):
            continue
        f = frame.copy()
        f["trade_date"] = pd.to_datetime(f["trade_date"])
        f = f.sort_values("trade_date")
        if start is not None:
            f = f[f["trade_date"] >= start]
        if f.empty:
            continue
        base = float(f["equity"].iloc[0])
        if not pd.notna(base) or base <= 0:
            continue
        fig.add_trace(go.Scatter(x=f["trade_date"], y=f["equity"] / base, name=T.label(name), mode="lines"))
        plotted += 1
    fig.update_layout(height=470, yaxis_title="Equity, rebased to 1.0", xaxis_title="",
                      hovermode="x unified", legend_title_text="")
    st.plotly_chart(fig)
    if not plotted:
        st.info("No `equity.parquet` to plot yet. Run a backtest first.")


def page_results() -> None:
    _intro("2 · Results")
    runs = [r for r in D.run_names("agent") if (D.run_path(r) / "metrics.json").exists()]
    if not runs:
        st.info(NO_RUNS)
        return
    run_id = st.selectbox("Agent run", runs, index=_default_index(runs, "agents_test"),
                          format_func=T.label, key="results_run")
    folder = D.run_path(run_id)
    metrics = D.read_json(folder / "metrics.json")
    if metrics is None:
        st.info(f"No `metrics.json` for `{run_id}` yet. Run the backtest:\n\n"
                f"`python -m src.run backtest --run-id {run_id}`")
        return

    interval = _interval(metrics, "sharpe")
    sharpe = _f(metrics.get("sharpe"))
    spend = D.run_spend_inr(D.traces(run_id))
    _tiles([("Trades", _s(metrics.get("n_trades"))), ("Win rate", _pct(metrics.get("win_rate"))),
            ("Profit factor", _f(metrics.get("profit_factor"))), ("Sharpe", sharpe)])
    _tiles([("Max drawdown", _pct(metrics.get("max_drawdown"))), ("CAGR", _pct(metrics.get("cagr"))),
            ("Total return", _pct(metrics.get("total_return"))),
            ("LLM spend (INR)", "—" if spend is None else f"₹{spend:,.0f}")])
    if interval:
        st.caption(f"Sharpe 95% interval: {_f(interval[0])} to {_f(interval[1])}.")

    curves = {}
    for name in D.run_names("agent") + D.run_names("baseline"):
        frame = D.read_parquet(D.run_path(name) / "equity.parquet")
        if frame is not None and not frame.empty:
            curves[name] = frame
    defaults = [name for name in [run_id, *DEFAULT_LINES] if name in curves]
    others = [name for name in curves if name not in defaults]
    more = st.multiselect("More baselines", others, format_func=T.label, key="results_more")
    if curves:
        _equity_chart(run_id, curves, defaults + more)

    main = D.eval_csv("main_results")
    takeaway = T.results_takeaway(main, D.eval_csv("significance"))
    if takeaway:
        st.info(takeaway)

    st.subheader("v1 against v2 rules")
    v1v2 = D.eval_csv("v1_vs_v2")
    if v1v2 is None:
        st.info("No `report/figures/eval/v1_vs_v2.csv` yet.")
    else:
        test = v1v2[v1v2["window"].astype(str) == "test"] if "window" in v1v2 else v1v2
        st.dataframe(T.friendly(test), hide_index=True)
        sentence = T.version_takeaway(v1v2)
        if sentence:
            st.caption(sentence)

    st.subheader("Is the difference significant?")
    sig = D.eval_csv("significance")
    if sig is None:
        st.info("No `report/figures/eval/significance.csv` yet.")
    else:
        band = sig.copy()
        band["significant?"] = [
            "yes" if (lo > 0 or hi < 0) else "no"
            for lo, hi in zip(band["ci_low"], band["ci_high"])
        ]
        st.dataframe(T.friendly(band), hide_index=True)
        st.caption("Significant = the 95% confidence interval of the Sharpe difference excludes 0.")

    st.subheader("Direction accuracy")
    direction = D.eval_csv("direction_test")
    if direction is None:
        st.info("No `report/figures/eval/direction_test.csv` yet.")
    else:
        keep = direction[direction["horizon_days"].isin([1, 5])] if "horizon_days" in direction else direction
        columns = [c for c in ["model", "horizon_days", "n", "accuracy", "brier"] if c in keep.columns]
        st.dataframe(T.friendly(keep[columns]), hide_index=True)
        sentence = T.direction_takeaway(direction)
        if sentence:
            st.caption(sentence)


# ---------------------------------------------------------------- 3. explain a plan
def _plans_of(run_id: str) -> pd.DataFrame:
    """One row per analysed stock: the plan from results.jsonl, the verdict with it."""
    records = []
    for row in D.results(run_id):
        plan = row.get("plan")
        if not plan:
            continue
        verdict = row.get("verdict") or {}
        records.append({"plan_id": plan.get("plan_id") or row.get("plan_id"),
                        "trade_date": plan.get("trade_date") or row.get("trade_date"),
                        "symbol": plan.get("symbol"), "setup": plan.get("setup"),
                        "direction": plan.get("direction"), "take_trade": plan.get("take_trade"),
                        "confidence": plan.get("confidence"), "holding_days": plan.get("holding_days"),
                        "stop_pct": plan.get("stop_pct"), "target_pct": plan.get("target_pct"),
                        "reward_risk": plan.get("reward_risk"), "ref_price": plan.get("ref_price"),
                        "vol_forecast": plan.get("vol_forecast"), "rationale": plan.get("rationale"),
                        "revision": plan.get("revision"),
                        "n_citations": len(plan.get("citations") or []),
                        "n_evidence": len(row.get("evidence") or []),
                        "verdict": verdict.get("verdict"),
                        "rule_flags": ",".join(verdict.get("rule_flags") or []),
                        "critic_reasons": " | ".join(verdict.get("reasons") or []),
                        "evidence": row.get("evidence") or [],
                        "evidence_summary": row.get("evidence_summary") or {}})
    return pd.DataFrame(records)


def _citations(claims: list[dict] | None) -> str:
    lines = []
    for claim in claims or []:
        cites = "; ".join(f"{c.get('evidence_id')} “{c.get('quote')}”" for c in claim.get("citations") or [])
        lines.append(f"- {claim.get('claim')} — {cites or 'no citation'}")
    return "\n".join(lines)


def _step_block(title: str, rows: list[dict]) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        for row in rows:
            out = _as_json(row.get("output"))
            st.caption(_meta_line(row.get("meta")))
            if title == "Retriever" and isinstance(out, dict) and "summary" in out:
                st.markdown(f"{out.get('summary')}")
                st.markdown(f"**Event type:** {_s(out.get('event_type'))} · "
                            f"**Sentiment:** {_f(out.get('sentiment'))}")
                st.markdown(_citations(out.get("key_points")) or "- no key points")
            elif title.startswith(("Bull", "Bear")) and isinstance(out, dict):
                st.markdown(f"{out.get('thesis')}")
                st.markdown(f"**Strength:** {_f(out.get('strength'))}")
                st.markdown(_citations(out.get("claims")) or "- no claims")
                if out.get("rebuttal"):
                    st.markdown(f"**Rebuttal:** {out.get('rebuttal')}")
            elif title == "Forecaster" and isinstance(out, dict):
                st.markdown(f"**Direction:** {_s(out.get('direction'))} · **Take trade:** "
                            f"{'yes' if out.get('take_trade') else 'no'} · **Confidence:** "
                            f"{_f(out.get('confidence'))} · **Holding days:** {_s(out.get('holding_days'))}")
                st.markdown(f"**Rationale:** {out.get('rationale')}")
                cites = out.get("key_citations") or []
                if cites:
                    st.markdown(_citations([{"claim": "Citations", "citations": cites}]))
            elif title == "Critic" and isinstance(out, dict):
                if "flags" in out:
                    st.markdown(f"**Rule flags:** {', '.join(out.get('flags') or []) or 'none'}")
                else:
                    st.markdown(f"**Verdict:** {_s(out.get('verdict'))} · **Instructions:** "
                                f"{_s(out.get('instructions'), 'none')}")
                    for reason in out.get("reasons") or []:
                        st.markdown(f"- {reason}")
            elif title == "Exit Monitor" and isinstance(out, dict):
                st.markdown(f"**Action:** {_s(out.get('action'))} · **Reason:** {_s(out.get('reason'))}")
            else:
                st.json(out)
            with st.expander("Raw prompt and JSON"):
                if row.get("prompt"):
                    st.code(str(row.get("prompt")), language="text")
                st.json(out)


def _evidence_block(evidence: list[dict], summary: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**Evidence the Retriever read** ({len(evidence)} items)")
        if summary.get("summary"):
            st.markdown(f"{summary.get('summary')}")
            st.markdown(f"**Event type:** {_s(summary.get('event_type'))} · "
                        f"**Sentiment:** {_f(summary.get('sentiment'))}")
        for item in evidence:
            text = _s(item.get("text"))
            st.markdown(f"- **{_s(item.get('evidence_id'))}** · {_s(item.get('kind'))} · "
                        f"{_day(item.get('published_at'))} · {_s(item.get('title'))}  \n"
                        f"  {text[:400] + ('…' if len(text) > 400 else '')}")


def _explain_cards(run_id: str, plan_id: str, plan_row: dict) -> None:
    traces = D.traces(run_id)
    if traces.empty:
        st.info(f"`traces.jsonl` for `{run_id}` has no steps.")
        return
    rows = traces[traces["plan_id"].astype(str) == str(plan_id)].copy()
    if rows.empty:
        st.info("This run kept no per-step trace for this plan.")
        return
    key = [c for c in ("plan_id", "agent", "kind", "output") if c in rows.columns]
    if "output" in rows.columns:            # a dict is not hashable; its JSON text is
        rows["output"] = rows["output"].map(lambda v: json.dumps(v, sort_keys=True, default=str))
    rows = rows.drop_duplicates(subset=key).sort_values("ts").to_dict("records")

    retriever = [r for r in rows if r.get("agent") == "retriever"]
    if retriever:
        _step_block("Retriever", retriever)
    evidence = plan_row.get("evidence") or []
    summary = plan_row.get("evidence_summary") or {}
    if evidence or summary:
        _evidence_block(evidence, summary)

    for side, name in (("bull", "Bull"), ("bear", "Bear")):
        sides = [r for r in rows if r.get("agent") == side]

        def said(row: dict) -> dict:
            out = _as_json(row.get("output"))
            return out if isinstance(out, dict) else {}

        opening = [r for r in sides if not said(r).get("rebuttal")]
        rebuttal = [r for r in sides if said(r).get("rebuttal")]
        if opening:
            _step_block(f"{name} opening", opening[:1])
        if rebuttal:
            _step_block(f"{name} rebuttal", rebuttal[:1])
    for agent, title in (("forecaster", "Forecaster"), ("critic", "Critic"), ("exit_monitor", "Exit Monitor")):
        found = [r for r in rows if r.get("agent") == agent]
        if found:
            _step_block(title, found)


def _price_figure(prices: pd.DataFrame, symbol: str, start, end, trades: pd.DataFrame | None = None):
    symbol_prices = prices[prices["symbol"] == symbol].sort_values("trade_date")
    symbol_prices = symbol_prices[(symbol_prices["trade_date"] >= start) & (symbol_prices["trade_date"] <= end)]
    if symbol_prices.empty:
        return None
    symbol_prices = symbol_prices.assign(
        scale=symbol_prices["raw_close"] / symbol_prices["close"].where(symbol_prices["close"] > 0))
    high = symbol_prices["high"].mul(symbol_prices["scale"])
    low = symbol_prices["low"].mul(symbol_prices["scale"])
    high_map = pd.Series(high.to_numpy(), index=pd.DatetimeIndex(symbol_prices["trade_date"]))
    low_map = pd.Series(low.to_numpy(), index=pd.DatetimeIndex(symbol_prices["trade_date"]))
    y_high = float(high.max())
    y_low = float(low.min())

    fig = go.Figure(go.Candlestick(
        x=symbol_prices["trade_date"], open=symbol_prices["raw_open"], high=high.to_numpy(),
        low=low.to_numpy(), close=symbol_prices["raw_close"], name=symbol))

    announcements = D.lake("announcements")
    if announcements is not None and not announcements.empty and \
            {"symbol", "published_at", "is_important"} <= set(announcements.columns):
        a = announcements[(announcements["symbol"] == symbol)
                          & announcements["is_important"].fillna(False).astype(bool)].copy()
        a["day"] = (pd.to_datetime(a["published_at"], utc=True).dt.tz_convert(IST)
                    .dt.tz_localize(None).dt.normalize())
        a = a[(a["day"] >= start) & (a["day"] <= end)].sort_values("day").tail(300)
        if not a.empty:
            category = a.get("category", pd.Series("", index=a.index)).fillna("").astype(str)
            summary = (a.get("summary", pd.Series("", index=a.index)).fillna("").astype(str)
                       .str.replace(r"\s+", " ", regex=True).str.slice(0, 160))
            fig.add_trace(go.Scatter(
                x=a["day"], y=a["day"].map(high_map).fillna(y_high) * 1.01, mode="markers",
                name="important announcement", marker={"symbol": "circle", "size": 8, "color": "#d62728"},
                text=category + ": " + summary, hovertemplate="%{text}<extra></extra>"))

    meetings = D.lake("board_meetings")
    if meetings is not None and not meetings.empty and {"symbol", "meeting_date"} <= set(meetings.columns):
        b = meetings[meetings["symbol"] == symbol].copy()
        b["day"] = pd.to_datetime(b["meeting_date"], errors="coerce").dt.normalize()
        b = b[(b["day"] >= start) & (b["day"] <= end)].dropna(subset=["day"]).sort_values("day").tail(200)
        if not b.empty:
            purpose = b.get("purpose", pd.Series("", index=b.index)).fillna("").astype(str)
            fig.add_trace(go.Scatter(
                x=b["day"], y=b["day"].map(low_map).fillna(y_low) * 0.99, mode="markers",
                name="board meeting", marker={"symbol": "diamond", "size": 9, "color": "#9467bd"},
                text="Board meeting: " + purpose, hovertemplate="%{text}<extra></extra>"))

    if trades is not None and not trades.empty:
        trades = trades.copy()
        for column in ("entry_date", "exit_date"):
            if column in trades.columns:
                trades[column] = pd.to_datetime(trades[column], errors="coerce")
        entries = trades[(trades["entry_date"] >= start) & (trades["entry_date"] <= end)]
        exits = trades[(trades["exit_date"] >= start) & (trades["exit_date"] <= end)]
        if not entries.empty:
            fig.add_trace(go.Scatter(
                x=entries["entry_date"], y=entries["entry_price"], mode="markers", name="entry",
                marker={"symbol": "triangle-up", "size": 13, "color": "#2ca02c"}))
        if not exits.empty:
            reason = exits.get("exit_reason", pd.Series("", index=exits.index)).astype(str)
            fig.add_trace(go.Scatter(
                x=exits["exit_date"], y=exits["exit_price"], mode="markers", name="exit",
                marker={"symbol": "triangle-down", "size": 13, "color": "#1f77b4"}, text=reason,
                hovertemplate="exit: %{text}<extra></extra>"))

    fig.update_layout(height=620, xaxis_rangeslider_visible=False, hovermode="closest",
                      legend={"orientation": "h", "y": 1.02}, margin={"t": 40})
    return fig


def _prices_for_chart() -> pd.DataFrame | None:
    prices = D.derived("prices_adj")
    if prices is None or prices.empty:
        return None
    needed = {"symbol", "trade_date", "raw_open", "raw_close", "close", "high", "low"}
    if not needed <= set(prices.columns):
        st.info("`prices_adj` is missing raw or adjusted price columns. Rebuild it with "
                "`python -m src.models prepare`.")
        return None
    prices = prices.copy()
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    return prices


def _price_and_events(inline_plan: dict | None = None, prefix: str = "events") -> None:
    """Candles with announcements, board meetings and (optionally) one plan's entry and exit."""
    prices = _prices_for_chart()
    if prices is None:
        st.info("No adjusted prices yet. Build them first:\n\n`python -m src.models prepare`")
        return
    symbols = sorted(prices["symbol"].dropna().astype(str).unique())
    default_symbol = str(inline_plan.get("symbol")) if inline_plan else symbols[0]
    symbol = st.selectbox("Symbol", symbols, index=_default_index(symbols, default_symbol),
                          key=f"{prefix}_symbol")
    symbol_prices = prices[prices["symbol"] == symbol].sort_values("trade_date")
    if inline_plan:
        plan_day = pd.Timestamp(inline_plan.get("trade_date"))
        index = symbol_prices["trade_date"].reset_index(drop=True)
        near = index.searchsorted(plan_day)
        lo = index[max(0, near - 30)] if len(index) else plan_day
        hi = index[min(len(index) - 1, near + 30)] if len(index) else plan_day
        st.caption(f"±30 trading days around the plan date: {_day(lo)} to {_day(hi)}.")
        trades = None
        run_id = inline_plan.get("run_id")
        if run_id and (D.run_path(run_id) / "trades.parquet").exists():
            all_trades = D.read_parquet(D.run_path(run_id) / "trades.parquet")
            if all_trades is not None and not all_trades.empty:
                trades = all_trades[all_trades["plan_id"].astype(str) == str(inline_plan.get("plan_id"))]
        fig = _price_figure(prices, symbol, lo, hi, trades)
    else:
        start, end = _date_range(symbol_prices, "trade_date", "events_dates", default_days=365)
        runs = _runs_with("trades.parquet")
        trades = None
        if runs:
            run_id = st.selectbox("Run for entries and exits", ["(none)"] + runs,
                                  format_func=lambda r: r if r == "(none)" else T.label(r),
                                  key=f"{prefix}_run")
            if run_id != "(none)":
                all_trades = D.read_parquet(D.run_path(run_id) / "trades.parquet")
                if all_trades is not None and not all_trades.empty:
                    trades = all_trades[all_trades["symbol"] == symbol]
        fig = _price_figure(prices, symbol, start, end, trades)
    if fig is None:
        st.info("No price rows for this symbol and date range.")
        return
    st.plotly_chart(fig)


def page_explain() -> None:
    _intro("3 · Explain a plan")
    runs = [r for r in D.run_names("agent") if (D.run_path(r) / "traces.jsonl").exists()
            and (D.run_path(r) / "results.jsonl").exists()]
    if not runs:
        st.info("No run with traces and results yet. Run one day first:\n\n"
                "`python -m src.run day --date 2025-07-15 --run-id agents_test`")
        return
    if st.session_state.get("explain_run") not in runs:
        st.session_state.pop("explain_run", None)
    chosen_run = {} if st.session_state.get("explain_run") in runs else \
        {"index": _default_index(runs, "agents_test")}
    run_id = st.selectbox("Run", runs, format_func=T.label, key="explain_run", **chosen_run)

    plans = _plans_of(run_id)
    if plans.empty:
        st.info(f"No plans in `results.jsonl` for `{run_id}`.")
        return
    plans["trade_date"] = pd.to_datetime(plans["trade_date"])
    filters = st.columns(2)
    symbols = filters[0].multiselect("Symbol", sorted(plans["symbol"].dropna().astype(str).unique()))
    verdicts = filters[1].multiselect("Critic verdict", sorted(plans["verdict"].dropna().astype(str).unique()))
    frame = plans
    if symbols:
        frame = frame[frame["symbol"].isin(symbols)]
    if verdicts:
        frame = frame[frame["verdict"].astype(str).isin(verdicts)]
    if frame.empty:
        st.info("No plan matches these filters.")
        return
    labels = {str(r["plan_id"]): T.plan_label(r) for r in frame.to_dict("records")}
    wanted = st.session_state.get("explain_plan")
    if wanted is None and run_id == "agents_test":
        wanted = WORKED_EXAMPLE        # nothing chosen yet: open the report's worked example
    rest = sorted((p for p in labels if p != wanted), key=lambda p: labels[p], reverse=True)
    if wanted in labels:
        options = [wanted, *rest]
    else:
        st.session_state.pop("explain_plan", None)
        options = rest
    plan_id = st.selectbox("Plan", options, format_func=lambda p: labels.get(p, p), key="explain_plan")
    plan_row = frame[frame["plan_id"].astype(str) == str(plan_id)].iloc[0].to_dict()

    st.subheader("The plan")
    with st.container(border=True):
        _plan_card(plan_row, run_id, key="explain_card")

    st.subheader("How the desk reached it")
    _explain_cards(run_id, plan_id, plan_row)

    st.subheader("Price around the plan")
    _price_and_events({**plan_row, "run_id": run_id, "plan_id": plan_id}, prefix="plan_chart")

    st.subheader("Price and events")
    st.caption("Pick any symbol and date range to see the announcements and board meetings the readers see.")
    _price_and_events()


# ---------------------------------------------------------------- 4. trade journal
def page_journal() -> None:
    _intro("4 · Trade journal")
    runs = _runs_with("trades.parquet")
    if not runs:
        st.info("No trade journal yet. Simulate a portfolio:\n\n"
                "`python -m src.run backtest --run-id agents_test`")
        return
    run_id = st.selectbox("Run", runs, index=_default_index(runs, "agents_test"),
                          format_func=T.label, key="journal_run")
    trades = D.read_parquet(D.run_path(run_id) / "trades.parquet")
    if trades is None or trades.empty:
        st.info(f"`trades.parquet` for `{run_id}` has no rows.")
        return
    trades = trades.copy()

    c1, c2, c3 = st.columns(3)
    with c1:
        symbols = st.multiselect("Symbol", sorted(trades["symbol"].dropna().astype(str).unique()))
    with c2:
        reasons = st.multiselect("Exit reason", sorted(trades["exit_reason"].dropna().astype(str).unique()))
    with c3:
        statuses = st.multiselect("Status", sorted(trades["status"].dropna().astype(str).unique()))

    frame = trades
    if symbols:
        frame = frame[frame["symbol"].isin(symbols)]
    if reasons:
        frame = frame[frame["exit_reason"].astype(str).isin(reasons)]
    if statuses:
        frame = frame[frame["status"].astype(str).isin(statuses)]
    st.caption(f"{len(frame)} of {len(trades)} trades")

    if frame.empty:
        st.info("No trade matches these filters.")
        return

    st.subheader("Summary by exit reason")
    summary = (frame.groupby("exit_reason", dropna=False)
               .agg(trades=("ret_net", "size"), mean_ret=("ret_net", "mean"),
                    total_net_pnl=("net_pnl", "sum"), mean_hold_days=("hold_days", "mean"))
               .reset_index())
    st.dataframe(T.friendly(summary, labels=("exit_reason",)), hide_index=True)

    histogram = frame.dropna(subset=["ret_net"])
    if not histogram.empty:
        fig = px.histogram(histogram, x="ret_net", nbins=40, title="Distribution of net return per trade")
        fig.update_layout(height=360, xaxis_title="Net return", yaxis_title="Trades", showlegend=False)
        st.plotly_chart(fig)

    st.subheader("Trades")
    columns = ["plan_id", "symbol", "entry_date", "exit_date", "exit_reason", "entry_price", "exit_price",
               "qty", "net_pnl", "ret_net", "hold_days", "status"]
    st.dataframe(T.friendly(frame[[c for c in columns if c in frame.columns]], labels=("exit_reason",)),
                 hide_index=True)


# ---------------------------------------------------------------- 5. evaluation
def _section(title: str, question: str, table: pd.DataFrame | None, takeaway: str | None,
             png: str | None = None, csv_name: str | None = None, wrap: bool = False) -> None:
    st.subheader(title)
    st.markdown(f"**Question:** {question}")
    if table is None:
        st.info(f"No `report/figures/eval/{csv_name or png or title.lower()}.csv` yet.")
        return
    shown = T.friendly(table)
    if wrap:                                   # a static table wraps long cells instead of clipping them
        st.table(shown)
    else:
        st.dataframe(shown, hide_index=True)
    if takeaway:
        st.info(takeaway)
    path = D.eval_png(png) if png else None
    if path is not None:
        st.image(str(path), caption=path.name)


def page_eval() -> None:
    _intro("5 · Evaluation")
    ablation = D.eval_csv("ablation")
    _section("Ablation", "Which part of the desk earns its place?", ablation,
             T.ablation_takeaway(ablation), csv_name="ablation", wrap=True)
    _section("Critic effect", "Does the Critic keep out trades that lose money?",
             D.eval_csv("critic_effect"), T.critic_takeaway(D.eval_csv("critic_effect")),
             png="critic_effect", csv_name="critic_effect")
    _section("Cost sensitivity", "How much of the result is Indian trading cost?",
             D.eval_csv("cost_sensitivity"), T.cost_takeaway(D.eval_csv("cost_sensitivity")),
             png="cost_sensitivity", csv_name="cost_sensitivity")

    calibration_summary = D.eval_csv("calibration_summary")
    _section("Calibration", "Does a stated confidence mean what it says?",
             calibration_summary, T.calibration_takeaway(calibration_summary),
             png="calibration", csv_name="calibration_summary")
    calibration = D.eval_csv("calibration")
    if calibration is not None:
        with st.expander("Calibration table, one row per plan"):
            st.dataframe(T.friendly(calibration), hide_index=True)

    _section("Hidden-name test", "Would the desk reach the same call without the company name?",
             D.eval_csv("hidden_name"), T.hidden_takeaway(D.eval_csv("hidden_name")), csv_name="hidden_name")

    explained = D.eval_csv("explain_summary")
    _section("Explanation checks", "Are the explanations backed by the evidence?",
             explained, T.explain_takeaway(explained), csv_name="explain_summary")
    per_plan = D.eval_csv("explain_checks")
    if per_plan is not None:
        with st.expander("Per-plan explanation checks"):
            st.dataframe(T.friendly(per_plan), hide_index=True)

    st.subheader("Rule search")
    st.markdown("**Question:** does a simple price rule hold up out of sample?")
    search = D.eval_csv("v3_search")
    confirm = D.eval_csv("v3_confirm")
    if search is None:
        st.info("No `report/figures/eval/v3_search.csv` yet.")
    else:
        top = search.sort_values("train_rank").head(10)
        st.dataframe(T.friendly(top, labels=()), hide_index=True)
        sentence = T.rule_takeaway(search, confirm)
        if sentence:
            st.info(sentence)
        st.caption("Rules are written up in `docs/STRATEGY_V2.md` and `docs/STRATEGY_V3.md`.")
    if confirm is not None:
        with st.expander("Confirmation rows for the top rules"):
            st.dataframe(T.friendly(confirm, labels=("rule", "source")), hide_index=True)

    _section("Model comparison", "Which Gemini model reads the desk better?",
             D.eval_csv("model_comparison"), T.model_takeaway(D.eval_csv("model_comparison")),
             csv_name="model_comparison")


# ---------------------------------------------------------------- 6. data status
def page_status() -> None:
    _intro("6 · Data status")

    st.subheader("Ingest tracker")
    counts = D.tracker_counts()
    if counts is None:
        st.info("No `data/ingest.sqlite` yet. Download data with `python -m src.ingest --help`.")
    else:
        pivot = counts.pivot_table(index="source", columns="status", values="n",
                                   fill_value=0, aggfunc="sum")
        pivot["total"] = pivot.sum(axis=1)
        st.dataframe(pivot.reset_index(), hide_index=True)

    st.subheader("Lake tables")
    summary = D.lake_summary()
    if summary.empty:
        st.info("No lake tables yet. Download data with `python -m src.ingest --help`.")
    else:
        st.dataframe(summary, hide_index=True)
        st.caption("From and To are the first and last date the table covers, so a short range is a gap.")

    st.subheader("LLM usage")
    usage = D.llm_usage()
    if usage is None:
        st.info("No LLM cache yet. Make a call first:\n\n"
                "`python -m src.run day --date 2025-07-15 --run-id agents_test`")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Spent (INR)", f"₹{float(usage.get('spent_inr') or 0):,.2f}")
        c2.metric("Budget (INR)", f"₹{float(usage.get('budget_inr') or 0):,.0f}")
        by_agent = pd.DataFrame(usage.get("by_agent") or [])
        if by_agent.empty:
            st.caption("No calls recorded yet.")
        else:
            by_agent["cost_inr"] = by_agent["cost_usd"] * float(D.CFG["llm"]["usd_inr"])
            st.dataframe(T.friendly(by_agent, labels=("agent",)), hide_index=True)

    st.subheader("Known data gaps")
    for line in T.gaps(D.eval_csv("main_results"), D.eval_csv("significance")):
        st.markdown(f"- {line}")


# ---------------------------------------------------------------- sidebar
OWNER_PAGES = {
    "Jithu Tagore": "Run the desk, Explain a plan (the trace)",
    "Rudresh Narwal": "Results, Evaluation, Trade journal",
    "Sruthi Narayanan": "Data status",
    "Mridul Shan": "Explain a plan (evidence and citations)",
    "Reventh Noel": "Explain a plan (debate and forecast)",
    "Guru Raghavendran": "Start here and the dashboard as a whole",
}


def _where_to_look() -> None:
    people = D.contributions()
    members = [str(row.get("member")) for row in people.to_dict("records")] \
        if people is not None and not people.empty else list(OWNER_PAGES)
    with st.sidebar.container(border=True):
        st.caption("**Where to look**")
        for name in members:
            pages = OWNER_PAGES.get(name)
            if pages:
                st.caption(f"{name} — {pages}")


PAGE_FUNCS = {
    "0 · Start here": page_start,
    "1 · Run the desk": page_run,
    "2 · Results": page_results,
    "3 · Explain a plan": page_explain,
    "4 · Trade journal": page_journal,
    "5 · Evaluation": page_eval,
    "6 · Data status": page_status,
}

st.title("Agentic swing-trade intelligence — NSE")
st.sidebar.caption("Explainable 3–10 day swing-trade plans for Nifty 50 stocks, and the tests that judge them.")
selected = st.sidebar.radio("Page", PAGES, index=0, key="nav_page")
_where_to_look()
PAGE_FUNCS[selected]()
