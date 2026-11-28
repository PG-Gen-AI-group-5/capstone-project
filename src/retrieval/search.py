"""Retrieval (tasks 8.1–8.5): hybrid BM25 + embedding search over announcements and news, never past as_of.

Announcement summaries are short, so each one is a single chunk (chunk id = doc id, offsets = whole text).
Embeddings come from Vertex `text-embedding-005` and live in a NumPy file (`data/vector/`), built once with
`python -m src.retrieval build`; without the file the search falls back to BM25 + recency.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import Config
from src.contracts import Citation, Evidence
from src.store.pit import PITStore

EMBED_MODEL = "text-embedding-005"
DIM = 256
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


class VectorStore:
    """doc_id -> unit vector, in data/vector/announcements.npz."""

    def __init__(self, cfg: Config):
        self.path = cfg.data_dir / "vector" / "announcements.npz"
        self.ids: dict[str, int] = {}
        self.vecs = np.zeros((0, DIM), dtype=np.float32)
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.ids = {d: i for i, d in enumerate(z["ids"])}
            self.vecs = z["vecs"]

    def get(self, doc_ids) -> np.ndarray | None:
        idx = [self.ids.get(d, -1) for d in doc_ids]
        if not self.ids or min(idx, default=-1) < 0:
            return None
        return self.vecs[idx]


def embed(client, texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    from google.genai import types
    out = []
    for i in range(0, len(texts), 100):
        r = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 100],
                                        config=types.EmbedContentConfig(output_dimensionality=DIM, task_type=task))
        out.extend(e.values for e in r.embeddings)
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-9)


def build_index(cfg: Config, since: str = "2024-10-01", log=print) -> dict:
    """Embed every announcement summary published since `since` (the agent windows plus look-back)."""
    from src.llm.client import LLM
    from src.store.db import read_table
    a = read_table(cfg, "announcements", columns=["doc_id", "category", "summary", "published_at"])
    a = a[a["published_at"] >= pd.Timestamp(since, tz="Asia/Kolkata")].drop_duplicates("doc_id")
    texts = (a["category"].fillna("") + ": " + a["summary"].fillna("")).str.slice(0, 1000).tolist()
    vecs = embed(LLM(cfg).client, texts)
    path = cfg.data_dir / "vector" / "announcements.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ids=a["doc_id"].to_numpy(dtype=str), vecs=vecs)
    log(f"embedded {len(texts)} announcements, {sum(map(len, texts))} chars -> {path}")
    return {"docs": len(texts), "chars": int(sum(map(len, texts)))}


class Retriever:
    def __init__(self, cfg: Config, store: PITStore, client=None):
        self.cfg, self.store, self.client = cfg, store, client
        self.vectors = VectorStore(cfg)
        self._qcache: dict[str, np.ndarray] = {}

    def _query_vec(self, query: str) -> np.ndarray | None:
        if self.client is None or not self.vectors.ids:
            return None
        if query not in self._qcache:
            self._qcache[query] = embed(self.client, [query], "RETRIEVAL_QUERY")[0]
        return self._qcache[query]

    def search(self, symbol: str, as_of, query: str, k: int = 8, days: int = 60) -> list[Evidence]:
        """Top-k announcements (+ recent news) for `symbol` published before as_of."""
        a = self.store.announcements(as_of, symbol, days=days)
        if a.empty:
            return self._news(symbol, as_of)
        a = a.drop_duplicates("doc_id").reset_index(drop=True)
        docs = (a["category"].fillna("") + ": " + a["summary"].fillna("")).tolist()
        from rank_bm25 import BM25Okapi
        bm = BM25Okapi([tokens(d) or ["_"] for d in docs]).get_scores(tokens(query))
        score = bm / bm.max() if bm.max() > 0 else np.zeros(len(docs))
        qv, dv = self._query_vec(query), self.vectors.get(a["doc_id"])
        if qv is not None and dv is not None:
            score = 0.5 * score + 0.5 * np.clip(dv @ qv, 0, 1)
        age = (pd.Timestamp(as_of) - a["published_at"]).dt.total_seconds() / 86400
        score = score + 0.3 * np.exp(-age.to_numpy() / 10) + 0.3 * a["is_important"].to_numpy(float)
        top = a.iloc[np.argsort(-score)[:k]].sort_values("published_at")
        ev = [Evidence(evidence_id=r.doc_id, symbol=symbol, kind="announcement",
                       published_at=r.published_at.isoformat(), title=str(r.category),
                       text=str(r.summary)[:1200]) for r in top.itertuples()]
        return ev + self._news(symbol, as_of)

    def _news(self, symbol: str, as_of, k: int = 5) -> list[Evidence]:
        n = self.store.news(as_of, symbol)
        if n.empty:
            return []
        n = n.sort_values("relevance", ascending=False).head(k)
        return [Evidence(evidence_id=f"news:{r.gkg_record_id}", symbol=symbol, kind="news",
                         published_at=r.published_at.isoformat(), title=str(r.source_domain), text=str(r.title))
                for r in n.itertuples()]


def check_citations(citations: list[Citation], evidence: list[Evidence]) -> dict:
    """Task 8.5: a citation is valid when its quote is an exact (case/space-normalised) substring of the
    cited evidence text. Returns counts and the bad citations."""
    norm = lambda s: " ".join(str(s).lower().split())
    texts = {e.evidence_id: norm(e.title + ": " + e.text) + " " + norm(e.text) for e in evidence}
    bad = [c for c in citations if c.evidence_id not in texts or norm(c.quote) not in texts[c.evidence_id]]
    return {"n": len(citations), "valid": len(citations) - len(bad), "bad": [c.model_dump() for c in bad]}


def evidence_after(evidence: list[Evidence], as_of) -> list[str]:
    """Look-ahead check used by the Critic: ids of evidence published at or after as_of."""
    t = pd.Timestamp(as_of)
    return [e.evidence_id for e in evidence if pd.Timestamp(e.published_at) >= t]

