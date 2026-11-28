"""The dashboard renders without an exception, on whatever data the repo has (task 19.1)."""
from __future__ import annotations

import sqlite3

import pytest

from src.config import ROOT

pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest

APP = str(ROOT / "src" / "dashboard" / "app.py")
PAGES = ["Overview", "Trade plans", "Trade journal", "Agent trace", "Event timeline", "What-if",
         "Calibration and ablation", "Data status"]


def test_dashboard_starts() -> None:
    at = AppTest.from_file(APP).run(timeout=60)
    assert not at.exception


def test_every_page_runs() -> None:
    at = AppTest.from_file(APP).run(timeout=60)
    assert not at.exception
    for page in PAGES:
        at.sidebar.radio[0].set_value(page)
        at.run(timeout=60)
        assert not at.exception, f"{page}: {at.exception}"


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
