"""Unit tests for the search core. They build a tiny index, so no downloads are needed
(except the embedding model, which fastembed caches after the first run)."""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import search as s  # noqa: E402


def test_fts_query_quotes_tokens_and_drops_stopwords():
    assert s.fts_query("What is the p-value?") == '"p-value"'
    assert s.fts_query('ridge "vs" lasso') == '"ridge" OR "lasso"'
    assert s.fts_query("the of") == '"the" OR "of"'  # only stopwords -> keep them
    assert s.fts_query("") == ""


def test_fts_query_is_safe_against_fts_syntax():
    q = s.fts_query('NEAR(a b) OR AND * "x')
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    con.execute("SELECT * FROM t WHERE t MATCH ?", (q,)).fetchall()  # must not raise


def test_rrf_rewards_documents_ranked_well_by_both():
    fused = s.SearchEngine.rrf([1, 2, 3], [3, 1, 4])
    assert fused[0] == 1 and fused[1] == 3
    assert set(fused) == {1, 2, 3, 4}


def test_snippet_highlights_and_escapes():
    text = "Intro. " * 50 + "Ridge regression adds an L2 penalty <b>to</b> the loss. " + "More. " * 50
    out = s.snippet(text, ["ridge", "penalty"])
    assert "<mark>Ridge</mark>" in out and "<mark>penalty</mark>" in out
    assert "&lt;b&gt;" in out and "<b>" not in out
    assert out.startswith("… ")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    d = tmp_path_factory.mktemp("index")
    docs = [
        ("wiki:1", "concept", "Wikipedia", "Ridge regression", "Ridge regression shrinks coefficients with an L2 penalty."),
        ("wiki:2", "concept", "Wikipedia", "Lasso (statistics)", "The lasso uses an L1 penalty and sets some coefficients to zero."),
        ("arxiv:1", "paper", "arXiv", "Deep learning for images", "Convolutional networks classify images."),
        ("se:stats:1", "qa", "Cross Validated", "How to interpret a p-value?", "What does p < 0.05 mean exactly?"),
    ]
    con = sqlite3.connect(d / "search.db")
    con.executescript("""
        CREATE TABLE docs (rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, type TEXT, source TEXT, title TEXT, text TEXT,
            answers TEXT, url TEXT, date TEXT, tags TEXT, score INTEGER, meta TEXT);
        CREATE VIRTUAL TABLE fts USING fts5(title, text, answers, tags, content='docs', content_rowid='rowid',
            tokenize='porter unicode61 remove_diacritics 2');""")
    con.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(i + 1, a, b, c, t, x, "", f"https://example.org/{i}", "", "", 0, "{}")
                     for i, (a, b, c, t, x) in enumerate(docs)])
    con.execute("INSERT INTO fts(rowid, title, text, answers, tags) SELECT rowid, title, text, answers, tags FROM docs")
    con.commit()
    con.close()
    from fastembed import TextEmbedding
    m = TextEmbedding(s.MODEL)
    E = np.vstack(list(m.passage_embed([f"{t}. {x}" for _, _, _, t, x in docs])))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.save(d / "embeddings.npy", E.astype(np.float16))
    (d / "info.json").write_text(json.dumps({"total": len(docs)}))
    return s.SearchEngine(d)


def test_keyword_finds_exact_terms(engine):
    assert engine.keyword("lasso")[0] == 2


def test_semantic_finds_meaning(engine):
    assert engine.semantic("penalized regression with squared coefficients")[0] in (1, 2)
    assert engine.semantic("meaning of a p-value below 0.05")[0] == 4


def test_search_filters_by_type_and_returns_snippets(engine):
    out = engine.search("penalty", type_="concept")
    assert out["results"] and all(r["type"] == "concept" for r in out["results"])
    assert "<mark>" in out["results"][0]["snippet"]
    assert out["counts"]["concept"] == 2


def test_bad_parameters_fall_back_to_defaults(engine):
    out = engine.search("ridge", mode="nonsense", type_="nonsense")
    assert out["mode"] == "hybrid" and out["type"] is None
