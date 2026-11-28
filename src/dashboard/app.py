"""Streamlit dashboard (tasks 19.1-19.9).

    streamlit run src/dashboard/app.py

The dashboard only reads `data/` and `report/figures/eval/`: it never calls an LLM and never writes
data. Every page shows the command that creates its input when that input is missing.
"""
from __future__ import annotations

import importlib.util
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import data as D

IST = "Asia/Kolkata"
AGENT_ORDER = ["planner", "retriever", "bull", "bear", "forecaster", "critic", "exit_monitor"]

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


def _goto_trace(run_id: str, plan_id: str) -> None:
    st.session_state["trace_run"] = run_id
    st.session_state["trace_plan"] = plan_id
    st.session_state["nav_page"] = "Agent trace"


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


# ---------------------------------------------------------------- 1. overview
def _equity_chart(run_id: str, equity: pd.DataFrame) -> None:
    equity = equity.copy()
    equity["trade_date"] = pd.to_datetime(equity["trade_date"])
    start = equity["trade_date"].min()
    curves = [(f"agent: {run_id}", equity)]
    curves += [(f"baseline: {b}", D.read_parquet(D.run_path(b) / "equity.parquet"))
               for b in D.run_names("baseline")]
    fig = go.Figure()
    plotted = 0
    for label, frame in curves:
        if frame is None or frame.empty or not {"trade_date", "equity"} <= set(frame.columns):
            continue
        f = frame.copy()
        f["trade_date"] = pd.to_datetime(f["trade_date"])
        f = f.sort_values("trade_date")
        f = f[f["trade_date"] >= start]
        if f.empty:
            continue
        base = float(f["equity"].iloc[0])
        if not pd.notna(base) or base <= 0:
            continue
        fig.add_trace(go.Scatter(x=f["trade_date"], y=f["equity"] / base, name=label, mode="lines"))
        plotted += 1
    fig.update_layout(height=460, yaxis_title="Equity, rebased to 1.0", xaxis_title="",
                      hovermode="x unified", legend_title_text="")
    st.plotly_chart(fig)
    if plotted == 1:
        st.caption("Baselines join this chart once data/runs/baseline_*/equity.parquet exists.")


def page_overview() -> None:
    st.header("Overview")
    runs = D.run_names("agent")
    if not runs:
        st.info(NO_RUNS)
        return
    run_id = st.selectbox("Agent run", runs, key="overview_run")
    folder = D.run_path(run_id)

    metrics = D.read_json(folder / "metrics.json")
    if metrics is None:
        st.info(f"No `metrics.json` for `{run_id}` yet. Run the backtest:\n\n"
                f"`python -m src.run backtest --run-id {run_id}`")
    else:
        interval = _interval(metrics, "sharpe")
        sharpe = _f(metrics.get("sharpe"))
        if interval:
            sharpe = f"{sharpe} ({_f(interval[0])} to {_f(interval[1])})"
        spend = D.run_spend_inr(D.traces(run_id))
        _tiles([("Trades", _s(metrics.get("n_trades"))), ("Win rate", _pct(metrics.get("win_rate"))),
                ("Profit factor", _f(metrics.get("profit_factor"))), ("Sharpe (95% interval)", sharpe)])
        _tiles([("Max drawdown", _pct(metrics.get("max_drawdown"))), ("CAGR", _pct(metrics.get("cagr"))),
                ("LLM spend (INR)", "—" if spend is None else f"₹{spend:,.0f}")])

    equity = D.read_parquet(folder / "equity.parquet")
    if equity is None or equity.empty or "equity" not in equity.columns:
        st.info(f"No `equity.parquet` for `{run_id}` yet. Run the backtest:\n\n"
                f"`python -m src.run backtest --run-id {run_id}`")
    else:
        _equity_chart(run_id, equity)

    st.subheader("Test-period baselines")
    baselines = D.eval_csv("baselines_test")
    if baselines is None:
        st.info("No `report/figures/eval/baselines_test.csv` yet — the test-period freeze and evaluation "
                "(tasks 16.9 and 18.4) write it.")
    else:
        st.dataframe(baselines)


# ---------------------------------------------------------------- 2. trade plans
def page_plans() -> None:
    st.header("Trade plans")
    runs = [r for r in D.run_names("agent") if (D.run_path(r) / "plans.parquet").exists()]
    if not runs:
        st.info("No trade plans yet. Generate a run first:\n\n"
                "`python -m src.run range --window test --run-id agents_test`")
        return
    run_id = st.selectbox("Agent run", runs, key="plans_run")
    plans = D.read_parquet(D.run_path(run_id) / "plans.parquet")
    if plans is None or plans.empty:
        st.info(f"`plans.parquet` for `{run_id}` is empty. Re-run the range, then "
                f"`python -m src.run backtest --run-id {run_id}`.")
        return
    plans = plans.copy()
    plans["trade_date"] = pd.to_datetime(plans["trade_date"])

    row1 = st.columns(2)
    with row1[0]:
        start, end = _date_range(plans, "trade_date", "plans_dates")
    with row1[1]:
        symbols = st.multiselect("Symbol", sorted(plans["symbol"].dropna().astype(str).unique()))
    row2 = st.columns(2)
    with row2[0]:
        verdicts = st.multiselect("Verdict",
                                  sorted(plans["verdict"].dropna().astype(str).unique()))
    with row2[1]:
        take = st.selectbox("Take trade", ["All", "Yes", "No"])

    frame = plans[(plans["trade_date"] >= start) & (plans["trade_date"] <= end)]
    if symbols:
        frame = frame[frame["symbol"].isin(symbols)]
    if verdicts:
        frame = frame[frame["verdict"].astype(str).isin(verdicts)]
    if take != "All":
        frame = frame[frame["take_trade"].astype("boolean").fillna(False).astype(bool)
                      == (take == "Yes")]
    st.caption(f"{len(frame)} of {len(plans)} plans")

    for i, p in enumerate(frame.to_dict("records")):
        plan_id = p.get("plan_id")
        header = (f"{_day(p.get('trade_date'))} · {_s(p.get('symbol'))} · "
                  f"{_s(p.get('setup'))} · {_s(p.get('direction'))} · confidence {_f(p.get('confidence'))}")
        with st.expander(header):
            st.markdown(
                f"**Setup:** {_s(p.get('setup'))} · **Direction:** {_s(p.get('direction'))} · "
                f"**Confidence:** {_f(p.get('confidence'))} · **Holding days:** {_s(p.get('holding_days'))}")
            st.markdown(
                f"**Stop:** {_pct(p.get('stop_pct'))} · **Target:** {_pct(p.get('target_pct'))} · "
                f"**Reward:risk:** {_f(p.get('reward_risk'))} · **Ref price:** {_f(p.get('ref_price'))} · "
                f"**Vol forecast:** {_pct(p.get('vol_forecast'))}")
            st.markdown(f"**Rationale:** {_s(p.get('rationale'))}")
            st.markdown(
                f"**Critic verdict:** {_s(p.get('verdict'))} · **Flags:** {_s(p.get('rule_flags'), 'none')} · "
                f"**Reasons:** {_s(p.get('critic_reasons'), 'none')}")
            st.markdown(
                f"**Bull / bear strength:** {_s(p.get('bull_strength'))} / {_s(p.get('bear_strength'))} · "
                f"**Evidence:** {_s(p.get('n_evidence'))} · **Citations:** {_s(p.get('n_citations'))} · "
                f"**Event:** {_s(p.get('event_type'))} · **Sentiment:** {_s(p.get('sentiment'))}")
            if isinstance(plan_id, str) and plan_id:
                st.button("Open agent trace", key=f"to_trace_{i}", on_click=_goto_trace,
                          args=(run_id, plan_id))


# ---------------------------------------------------------------- 3. trade journal
def page_journal() -> None:
    st.header("Trade journal")
    runs = _runs_with("trades.parquet")
    if not runs:
        st.info("No trade journal yet. Simulate a portfolio:\n\n"
                "`python -m src.run backtest --run-id agents_test`")
        return
    run_id = st.selectbox("Run", runs, key="journal_run")
    trades = D.read_parquet(D.run_path(run_id) / "trades.parquet")
    if trades is None or trades.empty:
        st.info(f"`trades.parquet` for `{run_id}` has no rows.")
        return
    trades = trades.copy()

    c1, c2, c3 = st.columns(3)
    with c1:
        symbols = st.multiselect("Symbol", sorted(trades["symbol"].dropna().astype(str).unique()))
    with c2:
        reasons = st.multiselect("Exit reason",
                                 sorted(trades["exit_reason"].dropna().astype(str).unique()))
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
    st.dataframe(summary)

    histogram = frame.dropna(subset=["ret_net"])
    if not histogram.empty:
        fig = px.histogram(histogram, x="ret_net", nbins=40, title="Distribution of net return per trade")
        fig.update_layout(height=360, xaxis_title="Net return", yaxis_title="Trades", showlegend=False)
        st.plotly_chart(fig)

    st.subheader("Trades")
    st.dataframe(frame)


# ---------------------------------------------------------------- 4. agent trace
def page_trace() -> None:
    st.header("Agent trace")
    runs = [r for r in D.run_names("agent") + D.run_names("baseline")
            if (D.run_path(r) / "traces.jsonl").exists()]
    if not runs:
        st.info("No traces yet. Run one day through the agents:\n\n"
                "`python -m src.run day --date 2025-07-15 --run-id smoke`")
        return
    if st.session_state.get("trace_run") not in runs:
        st.session_state.pop("trace_run", None)
    run_id = st.selectbox("Run", runs, key="trace_run")
    traces = D.traces(run_id)
    if traces.empty:
        st.info(f"`traces.jsonl` for `{run_id}` has no steps.")
        return

    plan_ids = [p for p in traces.get("plan_id", pd.Series(dtype=str)).dropna().astype(str).unique() if p]
    plan_id = None
    if plan_ids:
        if st.session_state.get("trace_plan") not in plan_ids:
            st.session_state.pop("trace_plan", None)
        plan_id = st.selectbox("Plan", plan_ids, key="trace_plan")
        traces = traces[traces["plan_id"].astype(str) == plan_id]
    else:
        st.caption("This run has no per-plan steps (only the planner), so all steps are shown.")

    traces = traces.copy()
    traces["agent"] = traces["agent"].fillna("unknown") if "agent" in traces.columns else "unknown"
    agents = sorted(traces["agent"].unique(),
                    key=lambda a: (AGENT_ORDER.index(a) if a in AGENT_ORDER else len(AGENT_ORDER), a))
    for agent in agents:
        st.subheader(agent.replace("_", " ").title())
        for row in traces[traces["agent"] == agent].itertuples(index=False):
            kind = _s(getattr(row, "kind", None))
            symbol = _s(getattr(row, "symbol", None))
            st.markdown(f"**{kind}** · {symbol} · {_when(getattr(row, 'ts', None))}")
            st.json(_as_json(getattr(row, "output", None)))
            meta = getattr(row, "meta", None)
            if isinstance(meta, dict) and meta:
                st.caption(
                    f"model {_s(meta.get('model'))} · cached {_s(meta.get('cached'))} · "
                    f"tokens {_s(meta.get('in_tok'))} in / {_s(meta.get('out_tok'))} out · "
                    f"cost ${_f(meta.get('cost_usd'), '.6f')}")
            prompt = getattr(row, "prompt", None)
            if prompt:
                with st.expander("Prompt"):
                    st.code(str(prompt), language="text")


# ---------------------------------------------------------------- 5. event timeline
def page_timeline() -> None:
    st.header("Event timeline")
    prices = D.derived("prices_adj")
    if prices is None or prices.empty:
        st.info("No adjusted prices yet. Build them first:\n\n`python -m src.models prepare`")
        return
    needed = {"symbol", "trade_date", "raw_open", "raw_close", "close", "high", "low"}
    if not needed <= set(prices.columns):
        st.info("`prices_adj` is missing raw or adjusted price columns. Rebuild it with "
                "`python -m src.models prepare`.")
        return
    prices = prices.copy()
    prices["trade_date"] = pd.to_datetime(prices["trade_date"])
    symbol = st.selectbox("Symbol", sorted(prices["symbol"].dropna().astype(str).unique()),
                          key="timeline_symbol")
    symbol_prices = prices[prices["symbol"] == symbol].sort_values("trade_date")
    start, end = _date_range(symbol_prices, "trade_date", "timeline_dates", default_days=365)
    symbol_prices = symbol_prices[(symbol_prices["trade_date"] >= start)
                                  & (symbol_prices["trade_date"] <= end)]
    if symbol_prices.empty:
        st.info("No price rows for this symbol and date range.")
        return

    symbol_prices = symbol_prices.assign(
        scale=symbol_prices["raw_close"] / symbol_prices["close"].where(symbol_prices["close"] > 0))
    symbol_prices["high_plot"] = symbol_prices["high"] * symbol_prices["scale"]
    symbol_prices["low_plot"] = symbol_prices["low"] * symbol_prices["scale"]
    high_map = symbol_prices.set_index("trade_date")["high_plot"]
    low_map = symbol_prices.set_index("trade_date")["low_plot"]
    y_high = float(symbol_prices["high_plot"].max())
    y_low = float(symbol_prices["low_plot"].min())

    fig = go.Figure(go.Candlestick(
        x=symbol_prices["trade_date"], open=symbol_prices["raw_open"],
        high=symbol_prices["high_plot"], low=symbol_prices["low_plot"],
        close=symbol_prices["raw_close"], name=symbol))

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

    runs = _runs_with("trades.parquet")
    if runs:
        run_id = st.selectbox("Run for entries and exits", ["(none)"] + runs, key="timeline_run")
        if run_id != "(none)":
            trades = D.read_parquet(D.run_path(run_id) / "trades.parquet")
            if trades is not None and not trades.empty:
                trades = trades[trades["symbol"] == symbol].copy()
                for column in ("entry_date", "exit_date"):
                    if column in trades.columns:
                        trades[column] = pd.to_datetime(trades[column], errors="coerce")
                entries = trades[(trades["entry_date"] >= start) & (trades["entry_date"] <= end)]
                exits = trades[(trades["exit_date"] >= start) & (trades["exit_date"] <= end)]
                if not entries.empty:
                    fig.add_trace(go.Scatter(
                        x=entries["entry_date"], y=entries["entry_price"], mode="markers", name="entry",
                        marker={"symbol": "triangle-up", "size": 12, "color": "#2ca02c"}))
                if not exits.empty:
                    reason = exits.get("exit_reason", pd.Series("", index=exits.index)).astype(str)
                    fig.add_trace(go.Scatter(
                        x=exits["exit_date"], y=exits["exit_price"], mode="markers", name="exit",
                        marker={"symbol": "triangle-down", "size": 12, "color": "#1f77b4"}, text=reason,
                        hovertemplate="exit: %{text}<extra></extra>"))
    else:
        st.caption("No trade journal yet; entries and exits appear after a backtest.")

    fig.update_layout(height=620, xaxis_rangeslider_visible=False, hovermode="closest",
                      legend={"orientation": "h", "y": 1.02}, margin={"t": 40})
    st.plotly_chart(fig)


# ---------------------------------------------------------------- 6. what-if
def page_whatif() -> None:
    st.header("What-if simulator")
    if importlib.util.find_spec("src.whatif") is None:
        st.info("What-if simulator: run `python -m src.whatif --help`")
        return
    st.caption("Live LLM calls; repeated questions are answered from the cache for free.")
    c1, c2 = st.columns(2)
    symbol = c1.text_input("Symbol", "INFY")
    trade_date = c2.date_input("Trade date", value=pd.Timestamp("2025-07-15").date())
    if not st.button("Run what-if"):
        return
    from src.whatif import run_whatif

    try:
        try:
            result = run_whatif(D.CFG, symbol=symbol, trade_date=str(trade_date))
        except TypeError:
            result = run_whatif(D.CFG, symbol, str(trade_date))
    except Exception as exc:  # noqa: BLE001  show the failure instead of crashing the page
        st.error(f"What-if failed: {exc}")
        return
    st.json(_as_json(result))


# ---------------------------------------------------------------- 7. calibration and ablation
def page_eval() -> None:
    st.header("Calibration and ablation")
    shown = False
    for name, label in [("ablation", "Ablation"), ("calibration", "Calibration"),
                        ("hidden_name", "Hidden-name test"), ("explain_checks", "Explanation checks")]:
        table = D.eval_csv(name)
        if table is not None:
            st.subheader(label)
            st.dataframe(table)
            shown = True
    for png in D.eval_pngs():
        st.image(str(png), caption=png.name)
        shown = True
    if not shown:
        st.info("No evaluation files yet. The evaluation steps (tasks 18.4-18.7) write "
                "`report/figures/eval/*.csv` and `*.png`.")


# ---------------------------------------------------------------- 8. data status
def page_status() -> None:
    st.header("Data status")

    st.subheader("Ingest tracker")
    counts = D.tracker_counts()
    if counts is None:
        st.info("No `data/ingest.sqlite` yet. Download data with `python -m src.ingest --help`.")
    else:
        pivot = counts.pivot_table(index="source", columns="status", values="n",
                                   fill_value=0, aggfunc="sum")
        pivot["total"] = pivot.sum(axis=1)
        st.dataframe(pivot.reset_index())

    st.subheader("Lake tables")
    summary = D.lake_summary()
    if summary.empty:
        st.info("No lake tables yet. Download data with `python -m src.ingest --help`.")
    else:
        st.dataframe(summary)

    st.subheader("LLM usage")
    usage = D.llm_usage()
    if usage is None:
        st.info("No LLM cache yet. Make a call first:\n\n"
                "`python -m src.run day --date 2025-07-15 --run-id smoke`")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Spent (INR)", f"₹{float(usage.get('spent_inr') or 0):,.2f}")
        c2.metric("Budget (INR)", f"₹{float(usage.get('budget_inr') or 0):,.0f}")
        by_agent = pd.DataFrame(usage.get("by_agent") or [])
        if by_agent.empty:
            st.caption("No calls recorded yet.")
        else:
            by_agent["cost_inr"] = by_agent["cost_usd"] * float(D.CFG["llm"]["usd_inr"])
            st.dataframe(by_agent)


PAGES = {
    "Overview": page_overview,
    "Trade plans": page_plans,
    "Trade journal": page_journal,
    "Agent trace": page_trace,
    "Event timeline": page_timeline,
    "What-if": page_whatif,
    "Calibration and ablation": page_eval,
    "Data status": page_status,
}

st.title("Agentic swing-trade intelligence — NSE")
st.sidebar.caption("Read-only. Reads `data/` and `report/figures/eval/`; spends no LLM money.")
page = st.sidebar.radio("Page", list(PAGES), key="nav_page")
PAGES[page]()
