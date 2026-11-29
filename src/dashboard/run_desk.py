"""Logic behind the "Run the desk" page: day list, cache check, candidates table, live progress.

No Streamlit here, so the page and the tests can share it. The page supplies the Desk; this module
only reads run folders and formats what the Planner returns.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pandas as pd

LIVE_ID = "dashboard_live"
MIN_DATE = "2025-02-01"                     # fallback when config.yaml has no training cutoff
CACHE_RUNS = (LIVE_ID, "agents_test", "agents_calib")   # days already run, so the prompts hit the cache
NEW_DAY_NOTE = "New day: about ₹2–3"

_lock = threading.Lock()                    # guards results.jsonl appends
_registry_lock = threading.Lock()           # guards REGISTRY
REGISTRY: dict[str, tuple[threading.Thread | None, dict]] = {}


def run_folder(cfg, run_id: str = LIVE_ID) -> Path:
    return cfg.data_dir / "runs" / run_id


def min_date(cfg) -> str:
    """First day after the latest documented knowledge cutoff of the configured models."""
    from src.llm.client import training_cutoff

    llm = cfg.get("llm") or {}
    try:
        cutoff = training_cutoff(cfg, (llm.get("models") or {}).values())
    except (KeyError, ValueError):
        cutoff = llm.get("training_cutoff")
    if not cutoff:
        return MIN_DATE
    return str((pd.Timestamp(cutoff) + pd.Timedelta(days=1)).date())


# ---------------------------------------------------------------- days
def feature_days(cfg, start: str | None = None) -> pd.DatetimeIndex:
    """Trading days that have a feature row and start on or after `start`."""
    path = Path(cfg.derived_dir) / "features_daily" / "features_daily.parquet"
    if not path.exists():
        return pd.DatetimeIndex([])
    start = start or min_date(cfg)
    df = pd.read_parquet(path, columns=["trade_date", "ready"])
    days = pd.DatetimeIndex(sorted(pd.to_datetime(df.loc[df["ready"].astype(bool), "trade_date"]).unique()))
    return days[days >= pd.Timestamp(start)]


def cached_days(cfg, runs=CACHE_RUNS) -> set[str]:
    """Days whose prompts were already asked by one of `runs`, so a replay costs nothing."""
    from src.run import done_days

    out: set[str] = set()
    for run_id in runs:
        out |= done_days(run_folder(cfg, run_id) / "results.jsonl")
    return out


def is_cached(cfg, trade_date, runs=CACHE_RUNS) -> bool:
    return str(trade_date) in cached_days(cfg, runs)


def cost_note(cached: bool) -> str:
    return "Replay: free" if cached else NEW_DAY_NOTE


def key_available() -> bool:
    """True when the Vertex service-account key that new LLM calls need is on disk."""
    import os
    from pathlib import Path as _Path
    key = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    return bool(key) and _Path(key).exists()


def spend(cfg) -> dict:
    """LLM spend and budget exactly as `python -m src.run usage` reports it."""
    from src.llm.client import LLM
    return LLM(cfg).usage()


# ---------------------------------------------------------------- step 1: setups
CANDIDATE_COLUMNS = ["Symbol", "Setup", "20-day return", "RSI", "vs Nifty (20d)",
                     "Important news, 10 days", "Results within 10 days"]


def candidates_table(desk, trade_date) -> pd.DataFrame:
    """The Planner's input for one day, in readable columns. No LLM call."""
    from src.agents.planner import candidates

    found = candidates(desk, trade_date)
    if found is None or found.empty:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    return pd.DataFrame({
        "Symbol": found["symbol"].astype(str).to_numpy(),
        "Setup": found["setup"].astype(str).str.replace("_", " ").to_numpy(),
        "20-day return": found["ret_20"].astype(float).to_numpy(),
        "RSI": (found["rsi14"].astype(float) * 100).to_numpy(),
        "vs Nifty (20d)": found["rs_nifty_20"].astype(float).to_numpy(),
        "Important news, 10 days": found["n_important_10d"].fillna(0).astype(int).to_numpy(),
        "Results within 10 days": ["yes" if v else "no" for v in found["results_ahead"]],
    })


# ---------------------------------------------------------------- step 2: the run
def append_rows(folder: Path, rows: list[dict]) -> None:
    """Append one day's rows to results.jsonl, the same format `run_range` writes."""
    if not rows:
        return
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with _lock, open(folder / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, default=str) + "\n" for r in rows)


def live_steps(folder: Path, trade_date: str, since: float | None = None) -> pd.DataFrame:
    """Trace rows this dashboard wrote for one day, oldest first."""
    path = Path(folder) / "traces.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if str(row.get("trade_date")) != str(trade_date):
            continue
        if since is not None and float(row.get("ts") or 0) < since:
            continue
        rows.append(row)
    return pd.DataFrame(rows)


def step_line(row: dict) -> str:
    """One progress line: agent, symbol, kind, cached or new, cost."""
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    agent = str(row.get("agent") or "—").replace("_", " ")
    symbol = str(row.get("symbol") or "the day")
    kind = str(row.get("kind") or "step").replace("llm", "LLM call")
    cached = {True: "cached", False: "new"}.get(meta.get("cached"), "free")
    cost = float(meta.get("cost_usd") or 0.0)
    return f"**{agent}** · {symbol} · {kind} · {cached} · ${cost:.4f}"


def progress_markdown(steps: pd.DataFrame, limit: int = 20) -> str:
    """One line per (agent, stock), in the order they first appear, with a call count and the cost."""
    if steps is None or steps.empty:
        return "_Waiting for the Planner…_"
    order: list[tuple[str, str]] = []
    grouped: dict[tuple[str, str], dict] = {}
    for row in steps.to_dict("records"):
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        key = (str(row.get("agent") or "—"), str(row.get("symbol") or "the day"))
        if key not in grouped:
            order.append(key)
            grouped[key] = {"calls": 0, "cost": 0.0, "cached": True}
        entry = grouped[key]
        entry["calls"] += 1
        entry["cost"] += float(meta.get("cost_usd") or 0.0)
        if meta.get("cached") is False:
            entry["cached"] = False
    lines = []
    for agent, symbol in order[-limit:]:
        entry = grouped[(agent, symbol)]
        state = "cached" if entry["cached"] else "new"
        lines.append(f"**{agent.replace('_', ' ')}** · {symbol} · {entry['calls']} step(s) · "
                     f"{state} · ${entry['cost']:.4f}")
    if len(order) > limit:
        lines.insert(0, f"_{len(order) - limit} earlier steps hidden_")
    return "\n\n".join(lines)


def run_state(trade_date: str) -> dict | None:
    """This day's last run state: status, message, rows and start time; None before the first run."""
    with _registry_lock:
        entry = REGISTRY.get(str(trade_date))
    return None if entry is None else entry[1]


def run_is_live(trade_date: str) -> bool:
    """True while a worker thread for this day is still running."""
    with _registry_lock:
        entry = REGISTRY.get(str(trade_date))
    return bool(entry and entry[0] is not None and entry[0].is_alive())


def record_status(trade_date: str, status: str, message: str = "") -> None:
    """Store a failure that happened before a thread could start, so the page can still show it."""
    with _registry_lock:
        REGISTRY[str(trade_date)] = (None, {"status": status, "message": message, "rows": 0,
                                            "started": time.time()})


def run_day_in_background(desk, trade_date: str, folder: Path, on_done=None) -> threading.Thread:
    """Run one day on a worker thread, once: a second call for a live day returns the same thread.

    The state lives in REGISTRY in this module, not on the page, so a Streamlit rerun re-attaches to a
    run that is still going and can show its progress or its final outcome.
    """
    day = str(trade_date)

    def work(state: dict) -> None:
        try:
            from src.graph.build import day_graph
            from src.llm.client import BudgetExceeded
            from src.run import run_day

            rows = run_day(desk, day, day_graph(desk), write=lambda r: append_rows(folder, r))
            append_rows(folder, rows)
            state["rows"] = len(rows)
            errors = [str(r.get("error")) for r in rows if "error" in r]
            if errors:
                state["status"] = "offline" if not key_available() else "error"
                state["message"] = "Some rows for this day failed:\n\n" + "\n\n".join(errors[:5])
                return
            if on_done is not None:
                on_done()
            state["status"] = "done"
        except BudgetExceeded:
            if on_done is not None:          # collect the plans that finished before the cap
                on_done()
            state["status"] = "budget"
            state["message"] = "The LLM budget is used up, so this day stopped part way. Days already cached still replay."
        except LookupError as exc:
            state["status"] = "offline"
            state["message"] = (f"This day is not fully cached, and the dashboard is offline, so the desk cannot "
                                f"ask the model: {exc}")
        except Exception as exc:  # noqa: BLE001  show the failure on the page instead of losing the thread
            state["status"] = "error"
            state["message"] = f"The run stopped: {exc}"

    with _registry_lock:
        existing = REGISTRY.get(day)
        if existing is not None and existing[0] is not None and existing[0].is_alive():
            return existing[0]
        state = {"status": "running", "message": "", "rows": 0, "started": time.time()}
        thread = threading.Thread(target=work, args=(state,), daemon=True)
        REGISTRY[day] = (thread, state)
        thread.start()
    return thread
