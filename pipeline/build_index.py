"""Build the search index from the collected documents.

Outputs (in data/index/):
  search.db        SQLite database: a `docs` table + an FTS5 full-text index (BM25 ranking)
  embeddings.npy   one normalised 384-d vector per document (float16), row i = docs.rowid i+1
  info.json        counts per source and build date

Usage: python pipeline/build_index.py [--no-embed]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from datetime import date

import numpy as np

from common import RAW, ROOT, read_jsonl

OUT = ROOT / "data" / "index"
MODEL = "BAAI/bge-small-en-v1.5"
SOURCES = ["arxiv", "stackexchange", "wikipedia", "docs"]
EMBED_CHARS = 500  # title + first ~500 chars: ~2.5x faster on CPU; BM25 still covers the full text


def load_docs() -> list[dict]:
    docs, seen = [], set()
    for name in SOURCES:
        path = RAW / f"{name}.jsonl"
        if not path.exists():
            print(f"  (missing {path.name}, skipped)")
            continue
        rows = read_jsonl(path)
        kept = 0
        for d in rows:
            if d["id"] in seen or not d.get("title") or not d.get("text"):
                continue
            seen.add(d["id"])
            d.setdefault("answers", "")
            docs.append(d)
            kept += 1
        print(f"  {name}: {kept:,} documents")
    return docs


def build_db(docs: list[dict]) -> None:
    db_path = OUT / "search.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript("""
        CREATE TABLE docs (
            rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, type TEXT, source TEXT, title TEXT, text TEXT,
            answers TEXT, url TEXT, date TEXT, tags TEXT, score INTEGER, meta TEXT);
        CREATE VIRTUAL TABLE fts USING fts5(
            title, text, answers, tags, content='docs', content_rowid='rowid',
            tokenize='porter unicode61 remove_diacritics 2');
    """)
    con.executemany(
        "INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [(i + 1, d["id"], d["type"], d["source"], d["title"], d["text"], d.get("answers", ""), d["url"],
          d.get("date", ""), " ".join(d.get("tags", [])), int(d.get("score", 0)), json.dumps(d.get("meta", {})))
         for i, d in enumerate(docs)])
    con.execute("INSERT INTO fts(rowid, title, text, answers, tags) SELECT rowid, title, text, answers, tags FROM docs")
    con.execute("INSERT INTO fts(fts) VALUES('optimize')")
    con.execute("CREATE INDEX idx_type ON docs(type)")
    con.commit()
    con.execute("VACUUM")
    con.close()
    print(f"  wrote {db_path.name} ({db_path.stat().st_size / 1e6:.0f} MB)")


def embed(docs: list[dict]) -> None:
    """Embed every document, reusing cached vectors for documents whose text has not changed."""
    texts = [f"{d['title']}. {d['text'][:EMBED_CHARS]}" for d in docs]
    keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    cache_path = ROOT / "data" / "embed_cache.npz"
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        z = np.load(cache_path)
        cache = dict(zip(z["keys"].tolist(), z["vecs"]))
    todo = [i for i, k in enumerate(keys) if k not in cache]
    print(f"  {len(texts) - len(todo):,} vectors from cache, {len(todo):,} to compute")
    t0 = time.time()
    if todo:
        from fastembed import TextEmbedding
        model = TextEmbedding(MODEL)
        for n, (i, v) in enumerate(zip(todo, model.passage_embed([texts[i] for i in todo], batch_size=64,
                                                                     parallel=0))):
            cache[keys[i]] = v.astype(np.float32)
            if (n + 1) % 5000 == 0:
                rate = (n + 1) / (time.time() - t0)
                print(f"  embedded {n + 1:,}/{len(todo):,} ({rate:.0f}/s, ~{(len(todo) - n) / rate / 60:.0f} min left)",
                      flush=True)
        np.savez(cache_path, keys=np.array(list(cache)), vecs=np.vstack(list(cache.values())).astype(np.float16))
    E = np.vstack([cache[k] for k in keys]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    np.save(OUT / "embeddings.npy", E.astype(np.float16))
    print(f"  wrote embeddings.npy {E.shape} in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true", help="only rebuild the keyword index")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading documents")
    docs = load_docs()
    print(f"Total: {len(docs):,}")
    build_db(docs)
    if not args.no_embed:
        embed(docs)
    counts: dict[str, int] = {}
    for d in docs:
        counts[d["source"]] = counts.get(d["source"], 0) + 1
    info = {"built": date.today().isoformat(), "total": len(docs), "model": MODEL,
            "by_type": {t: sum(d["type"] == t for d in docs) for t in ("paper", "qa", "concept", "docs")},
            "by_source": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}
    (OUT / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
