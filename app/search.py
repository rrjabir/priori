"""Priori search engine core: keyword (BM25), semantic (embeddings) and hybrid (RRF) retrieval."""
from __future__ import annotations

import html
import os
import json
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
TYPES = ("paper", "qa", "concept", "docs")
# BM25 column weights: title, text, answers, tags
BM25_WEIGHTS = (8.0, 1.0, 0.6, 3.0)
RRF_K = 60
CANDIDATES = 120
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BLEND = 0.5        # weight of the per-type rankings in the blended "All" view (0 = off)
BLEND_DEPTH = 20
STOP = set("""a an and are as at be by can do does for from how i if in into is it its of on or that the this to
vs versus what when where which who why with without my your we you use using""".split())
TOKEN = re.compile(r"[a-z0-9][a-z0-9'+#.\-]*[a-z0-9+#]|[a-z0-9]", re.I)


def tokens(q: str) -> list[str]:
    return [t for t in (m.group(0).lower() for m in TOKEN.finditer(q)) if t not in STOP] or \
           [m.group(0).lower() for m in TOKEN.finditer(q)]


def fts_query(q: str) -> str:
    """Turn free text into a safe FTS5 query: every token quoted, combined with OR (BM25 ranks them)."""
    toks = []
    for t in tokens(q):
        t = t.replace('"', "")
        if t:
            toks.append(f'"{t}"')
    return " OR ".join(toks)


class SearchEngine:
    def __init__(self, index_dir: str | Path):
        index_dir = Path(index_dir)
        self.con = sqlite3.connect(f"file:{index_dir / 'search.db'}?mode=ro", uri=True, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        # kept as float16 (half the memory: fits small free hosting plans); scored in float32 chunks
        self.E = np.load(index_dir / "embeddings.npy").astype(np.float16)
        self.type_of = np.array([r[0] for r in self.con.execute("SELECT type FROM docs ORDER BY rowid")])
        self.info = json.loads((index_dir / "info.json").read_text(encoding="utf-8"))
        assert len(self.type_of) == len(self.E), "embeddings and database are out of sync - rebuild the index"
        self._model = None

    # ------------------------------------------------------------------ retrieval
    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(MODEL, threads=int(os.environ.get("EMBED_THREADS", "0")) or None)
        return self._model

    @lru_cache(maxsize=2048)
    def _qvec(self, q: str) -> np.ndarray:
        # bge models are trained with an instruction in front of queries (not documents);
        # fastembed's query_embed does not add it for this model, so we do.
        v = next(iter(self.model.embed([QUERY_PREFIX + q]))).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    def keyword(self, q: str, k: int = CANDIDATES, type_: str | None = None) -> list[int]:
        match = fts_query(q)
        if not match:
            return []
        w = ", ".join(str(x) for x in BM25_WEIGHTS)
        sql = (f"SELECT fts.rowid FROM fts JOIN docs ON docs.rowid = fts.rowid WHERE fts MATCH ? "
               f"{'AND docs.type = ?' if type_ else ''} ORDER BY bm25(fts, {w}) LIMIT ?")
        args = (match, type_, k) if type_ else (match, k)
        return [r[0] for r in self.con.execute(sql, args)]

    @lru_cache(maxsize=16)
    def _scores(self, q: str) -> np.ndarray:
        """Cosine similarity of the query with every document (vectors are pre-normalised)."""
        v = self._qvec(q)
        return np.concatenate([self.E[i:i + 8192].astype(np.float32) @ v for i in range(0, len(self.E), 8192)])

    def semantic(self, q: str, k: int = CANDIDATES, type_: str | None = None) -> list[int]:
        scores = self._scores(q)
        if type_:
            scores = np.where(self.type_of == type_, scores, -np.inf)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [int(i) + 1 for i in top if np.isfinite(scores[i])]  # rowids start at 1

    @staticmethod
    def rrf(*rankings: list[int], k: int = RRF_K, weights: list[float] | None = None) -> list[int]:
        """Reciprocal Rank Fusion: sum of w / (k + rank) over the rankings a document appears in."""
        score: dict[int, float] = {}
        for j, ranking in enumerate(rankings):
            w = 1.0 if weights is None else weights[j]
            for rank, rid in enumerate(ranking):
                score[rid] = score.get(rid, 0.0) + w / (k + rank + 1)
        return sorted(score, key=score.get, reverse=True)

    def rank(self, q: str, mode: str = "hybrid", type_: str | None = None) -> list[int]:
        if mode == "keyword":
            return self.keyword(q, type_=type_)
        if mode == "semantic":
            return self.semantic(q, type_=type_)
        lists = [self.keyword(q, type_=type_), self.semantic(q, type_=type_)]
        weights = [1.0, 1.0]
        if type_ is None and BLEND > 0:
            # Blended results: the best matches *within* each type also vote, so a concept article or a
            # docs page can surface among tens of thousands of papers (like a web engine mixing in a
            # dictionary box). Papers are the largest type and already dominate the global lists.
            for t in TYPES:
                if t == "paper":
                    continue
                lists += [self.keyword(q, k=BLEND_DEPTH, type_=t), self.semantic(q, k=BLEND_DEPTH, type_=t)]
                weights += [BLEND, BLEND]
        return self.rrf(*lists, weights=weights)

    # ------------------------------------------------------------------ public API
    def search(self, q: str, mode: str = "hybrid", type_: str | None = None, page: int = 1,
               per_page: int = 10) -> dict:
        t0 = time.perf_counter()
        q = q.strip()[:300]
        if mode not in {"hybrid", "keyword", "semantic"}:
            mode = "hybrid"
        if type_ not in TYPES:
            type_ = None
        ranked = self.rank(q, mode, type_) if q else []
        # counts per type for the filter tabs (from the unfiltered candidate pool)
        pool = ranked if type_ is None else self.rank(q, mode, None)
        counts = {t: int(sum(1 for r in pool if self.type_of[r - 1] == t)) for t in TYPES}
        start = (page - 1) * per_page
        ids = ranked[start:start + per_page]
        rows = {r["rowid"]: r for r in self.con.execute(
            f"SELECT * FROM docs WHERE rowid IN ({','.join('?' * len(ids))})", ids)} if ids else {}
        terms = tokens(q)
        results = [self._result(rows[i], terms) for i in ids if i in rows]
        return {"query": q, "mode": mode, "type": type_, "page": page, "total": len(ranked), "counts": counts,
                "results": results, "took_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def _result(self, r: sqlite3.Row, terms: list[str]) -> dict:
        meta = json.loads(r["meta"] or "{}")
        body = r["text"] + (" " + r["answers"] if r["answers"] else "")
        return {"id": r["id"], "type": r["type"], "source": r["source"], "title": r["title"], "url": r["url"],
                "date": r["date"], "tags": (r["tags"] or "").split()[:6], "score": r["score"], "meta": meta,
                "snippet": snippet(body, terms)}

    def stats(self) -> dict:
        return self.info


def _stem(t: str) -> str:
    return t[:max(6, len(t) - 2)] if len(t) > 6 else t  # "theorem" -> "theore" (not "theory")


def snippet(text: str, terms: list[str], width: int = 300) -> str:
    """Pick the window of `text` with the most query-term hits and highlight them with <mark>."""
    if not text:
        return ""
    stems = sorted({_stem(t) for t in terms if len(t) > 1}, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(s) for s in stems) + r")[\w'-]*", re.I) if stems else None
    start = 0
    if pat:
        hits = [m.start() for m in pat.finditer(text[:20000])]
        if hits:
            best, best_n = hits[0], 0
            for h in hits:
                n = sum(1 for x in hits if h <= x < h + width)
                if n > best_n:
                    best, best_n = h, n
            start = max(0, best - 60)
            sp = text.rfind(" ", 0, start)
            start = sp + 1 if sp > start - 30 and start > 0 else start
    piece = text[start:start + width]
    end = piece.rfind(" ")
    if start + width < len(text) and end > width * 0.7:
        piece = piece[:end]
    out = html.escape(piece)
    if pat:
        out = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", out)
    return ("… " if start > 0 else "") + out + (" …" if start + len(piece) < len(text) else "")
