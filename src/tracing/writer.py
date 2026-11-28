"""Reasoning-trace logging (tasks 14.1–14.4): one JSON line per agent step, one file per run."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pandas as pd


class TraceWriter:
    def __init__(self, run_dir: Path, run_id: str):
        self.path = Path(run_dir) / "traces.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.lock = threading.Lock()

    def step(self, **fields) -> None:
        row = {"run_id": self.run_id, "ts": time.time(), **fields}
        line = json.dumps(row, default=str, ensure_ascii=False)
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def load_traces(run_dir: Path, plan_id: str | None = None, symbol: str | None = None) -> pd.DataFrame:
    """All trace steps of a run, optionally for one plan or stock (used by the dashboard)."""
    path = Path(run_dir) / "traces.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if plan_id is not None:
        df = df[df["plan_id"] == plan_id]
    if symbol is not None:
        df = df[df["symbol"] == symbol]
    return df.sort_values("ts").reset_index(drop=True)
