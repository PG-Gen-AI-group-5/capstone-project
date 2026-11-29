"""Cached, read-only data access for the dashboard (tasks 19.1-19.9).

Every loader returns None when its input is missing, so a page can show the command that
creates it. Nothing here calls an LLM (except the offline usage replay), writes a file, or
changes the repository; `read_table` and `load_traces` are the readers the rest of the app uses.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import Config
from src.store.db import read_table
from src.tracing.writer import load_traces

CFG = Config.load()
RUNS_DIR = CFG.data_dir / "runs"
EVAL_DIR = CFG.root / "report" / "figures" / "eval"
CONTRIBUTIONS = CFG.root / "report" / "contributions.csv"
TRIAL_PREFIXES = ("gate", "smoke", "daily")     # trial runs never appear in a picker

DATE_COLUMNS = ["trade_date", "published_at", "meeting_date", "date", "period_start", "announced_at",
                 "ingested_at"]


def run_path(run_id: str) -> Path:
    return RUNS_DIR / run_id


def run_names(kind: str = "agent") -> list[str]:
    """Run ids under data/runs: agent runs (not baseline_*) or baseline_* runs. Trial runs are hidden."""
    if not RUNS_DIR.exists():
        return []
    names = sorted(p.name for p in RUNS_DIR.iterdir()
                   if p.is_dir() and not p.name.startswith(TRIAL_PREFIXES))
    if kind == "baseline":
        return [n for n in names if n.startswith("baseline_")]
    return [n for n in names if not n.startswith("baseline_")]


# ---------------------------------------------------------------- cached file reads
@st.cache_data(show_spinner=False)
def _parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def _json(path: str, mtime: float):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _traces(folder: str, mtime: float) -> pd.DataFrame:
    return load_traces(Path(folder))


@st.cache_data(show_spinner=False)
def _table(name: str, layer: str) -> pd.DataFrame | None:
    try:
        return read_table(CFG, name, layer=layer)
    except FileNotFoundError:
        return None


def read_parquet(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return _parquet(str(path), path.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001  show the problem instead of crashing the page
        st.warning(f"Could not read {path}: {exc}")
        return None


def read_json(path: Path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return _json(str(path), path.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not read {path}: {exc}")
        return None


def read_csv(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return _csv(str(path), path.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not read {path}: {exc}")
        return None


def traces(run_id: str) -> pd.DataFrame:
    folder = run_path(run_id)
    path = folder / "traces.jsonl"
    if not path.exists():
        return pd.DataFrame()
    try:
        return _traces(str(folder), path.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not read {path}: {exc}")
        return pd.DataFrame()


def lake(name: str) -> pd.DataFrame | None:
    return _table(name, "lake")


def derived(name: str) -> pd.DataFrame | None:
    return _table(name, "derived")


def eval_csv(name: str) -> pd.DataFrame | None:
    return read_csv(EVAL_DIR / f"{name}.csv")


def eval_png(name: str) -> Path | None:
    path = EVAL_DIR / f"{name}.png"
    return path if path.exists() else None


def figure(name: str) -> Path | None:
    path = CFG.root / "report" / "figures" / f"{name}.png"
    return path if path.exists() else None


@st.cache_data(show_spinner=False)
def _rows(path: str, mtime: float) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def results(run_id: str) -> list[dict]:
    """The rows of data/runs/<run_id>/results.jsonl (one per analysed stock); [] when missing."""
    path = run_path(run_id) / "results.jsonl"
    if not path.exists():
        return []
    try:
        return _rows(str(path), path.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not read {path}: {exc}")
        return []


def contributions() -> pd.DataFrame | None:
    """report/contributions.csv: who owns which part of the system."""
    return read_csv(CONTRIBUTIONS)


# ---------------------------------------------------------------- derived summaries
def run_spend_inr(traces_df: pd.DataFrame) -> float | None:
    """LLM cost actually paid by one run: the cost_usd of its trace steps, in INR."""
    if traces_df is None or traces_df.empty or "meta" not in traces_df.columns:
        return None
    total = 0.0
    for meta in traces_df["meta"]:
        if isinstance(meta, dict):
            total += float(meta.get("cost_usd") or 0.0)
    return total * float(CFG["llm"]["usd_inr"])


def tracker_counts() -> pd.DataFrame | None:
    """data/ingest.sqlite `tasks` counted by source and status (opened read-only)."""
    path = CFG.tracker_db
    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query("SELECT source, status, COUNT(*) AS n FROM tasks GROUP BY source, status", con)
    finally:
        con.close()


def lake_summary() -> pd.DataFrame:
    """Row count and min/max of the main date column for every lake table that exists."""
    rows = []
    if not CFG.lake_dir.exists():
        return pd.DataFrame(columns=["table", "rows", "date_column", "min_date", "max_date"])
    for folder in sorted(p for p in CFG.lake_dir.iterdir() if p.is_dir()):
        if not any(folder.glob("*.parquet")):
            continue
        df = lake(folder.name)
        if df is None:
            continue
        date_col = next((c for c in DATE_COLUMNS if c in df.columns), None)
        lo = hi = None
        if date_col is not None:
            try:
                lo, hi = df[date_col].min(), df[date_col].max()
            except (TypeError, ValueError):
                pass
        rows.append({"table": folder.name, "rows": len(df), "date_column": date_col or "-",
                     "min_date": lo, "max_date": hi})
    return pd.DataFrame(rows)


def llm_usage() -> dict | None:
    """Spend and per-agent token counts from data/cache/llm.sqlite, opened read-only (no new calls, no writes).

    Same summary as LLM.usage(): spend comes from the `spent` table when it exists, else from `cache`."""
    path = CFG.data_dir / "cache" / "llm.sqlite"
    if not path.exists():
        return None
    con = None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            spent = float(con.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM spent").fetchone()[0])
        except sqlite3.OperationalError:              # an older cache: no spent table yet
            spent = float(con.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM cache").fetchone()[0])
        rows = con.execute("SELECT agent, model, COUNT(*), SUM(in_tok), SUM(out_tok), SUM(cost_usd) "
                           "FROM cache GROUP BY agent, model").fetchall()
    except sqlite3.Error as exc:                      # a locked or malformed DB must not crash the page
        st.warning(f"Could not read the LLM cache: {exc}")
        return None
    finally:
        if con is not None:
            con.close()
    usd_inr = float(CFG["llm"]["usd_inr"])
    return {"spent_usd": round(spent, 4), "spent_inr": round(spent * usd_inr, 2),
            "budget_inr": CFG["llm"]["budget_inr"],
            "by_agent": [dict(zip(["agent", "model", "calls", "in_tok", "out_tok", "cost_usd"], r))
                         for r in rows]}
