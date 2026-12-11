# Priori — a search engine for statisticians, data scientists & mathematicians

[![tests](https://github.com/rrjabir/priori/actions/workflows/tests.yml/badge.svg)](https://github.com/rrjabir/priori/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Live demo:** [priori-k1ok.onrender.com](https://priori-k1ok.onrender.com) (free hosting: the first search after a quiet period can take up to a minute while the server wakes up)

General web search is noisy for technical questions: you get SEO blog posts before the paper,
the Stack Exchange answer or the documentation page you actually need. **Priori** searches only
sources that statisticians, data scientists and mathematicians use, and understands that
*"L2 penalized least squares"* means **ridge regression** even when the words don't match.

![Priori search results](docs/screenshot.png)

## What it searches

**65,499 documents** from four kinds of sources:

| Type | Source | Documents | What you get |
|---|---|---|---|
| 📄 Papers | arXiv: stat.\*, math.ST/PR/OC/NA, cs.LG, econ.EM, q-fin.ST | 37,887 | title, abstract, authors, category |
| 💬 Q&A | Cross Validated, Math SE, Data Science SE, MathOverflow (top-voted threads) | 11,657 | question, top answers, votes, tags |
| 📘 Concepts | Wikipedia: statistics, probability, ML and mathematics articles | 6,078 | the article's lead section |
| 🛠️ Docs | scikit-learn, pandas, NumPy, SciPy, statsmodels | 9,877 | documentation sections, linked to the exact heading |

## How it works

```
 arXiv API ─┐
 Stack Exchange API ─┤   pipeline/fetch_*.py      pipeline/build_index.py             app/
 Wikipedia API ─┤  ──▶  collect + clean   ──▶  SQLite FTS5 (BM25)        ──▶  FastAPI  ──▶  web UI
 library docs ─┘       (JSON Lines)           + bge-small embeddings          /api/search
```

1. **Collection** — polite collectors for each source (rate limits, retries, robots.txt).
   Long documentation pages are split into sections, so a result links straight to the right heading.
2. **Keyword index** — SQLite **FTS5** with Porter stemming and **BM25** ranking; titles weigh 8×
   more than body text, tags 3×.
3. **Semantic index** — every document is embedded with
   [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions, run
   locally on CPU through ONNX with [fastembed](https://github.com/qdrant/fastembed)). A query is
   embedded the same way and compared with every document by cosine similarity — a plain NumPy
   matrix-vector product, fast enough for this corpus without a vector database.
4. **Hybrid ranking** — the two rankings are merged with **Reciprocal Rank Fusion**
   (`score = Σ w / (60 + rank)`), which needs no score calibration between BM25 and cosine similarity.
   In the "All" view the best matches *within* each non-paper type also vote (weight 0.5), so a
   definition article or a docs page can surface among tens of thousands of papers — the way a web
   search engine mixes a dictionary box into its results.
5. **Web app** — FastAPI serves a JSON API and a single-page UI with type filters, a ranking switch,
   highlighted snippets and LaTeX rendering (KaTeX) for math in snippets.

## Evaluation

How do we know the ranking is any good? [`eval/evaluate.py`](eval/evaluate.py) measures it on three
test sets, comparing keyword-only, AI-only and hybrid ranking (cut-off 10):

- **Duplicates (557 queries)** — real Stack Exchange questions that moderators closed as duplicates.
  The query is the duplicate's title; the right answer is the original question. People describe the
  same problem in different words, so this tests robustness to phrasing.
- **Concepts (42 queries)** — descriptions that avoid the concept's name, e.g. *"L2 penalized least
  squares"* → the *Ridge regression* article.
- **How-to (22 queries)** — practical library questions, e.g. *"fill missing values in a dataframe"* →
  `pandas.DataFrame.fillna`.

| Test set | Queries | Method | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| Duplicates (Stack Exchange) | 557 | Keyword (BM25) | 0.459 | 0.284 | 0.322 |
|  |  | AI (embeddings) | 0.583 | 0.369 | 0.418 |
|  |  | Hybrid (RRF) | **0.627** | **0.394** | **0.447** |
| Concepts (paraphrased) | 42 | Keyword (BM25) | 0.405 | 0.182 | 0.235 |
|  |  | AI (embeddings) | 0.143 | 0.036 | 0.061 |
|  |  | Hybrid (RRF) | **0.476** | **0.312** | **0.353** |
| How-to (library docs) | 22 | Keyword (BM25) | 0.466 | 0.325 | 0.326 |
|  |  | AI (embeddings) | **0.554** | **0.613** | **0.479** |
|  |  | Hybrid (RRF) | 0.604 | 0.529 | 0.473 |

**What the evaluation showed:**

- **Hybrid beats keyword search on every test set** — on duplicate questions it finds the original
  in the top 10 for 63% of queries vs 46% for BM25 (nDCG +39%).
- **The evaluation caught a real bug.** The first run gave the AI ranking a score of 0.000 on concepts.
  The cause: `bge` models expect an instruction in front of queries, and the embedding library was not
  adding it. Adding it raised AI nDCG on duplicates from 0.352 to 0.418 and moved, for example, the
  *ROC curve* article from rank 2,628 to 32 for its test query.
- **AI-only search struggles with concept lookups** (nDCG 0.061): with 38k papers in the index, the
  embedding model prefers specialised papers over the general article. Blending per-type rankings
  fixed this in the hybrid (0.234 → 0.353). The blend weight was chosen from four values
  (0, 0.3, 0.5, 1.0) on these same test sets, so the hybrid numbers are slightly optimistic.
- **For library how-to questions, AI-only ranks the right page first more often** (MRR 0.61 vs 0.53),
  while hybrid finds more of the relevant pages (recall 0.60). Docs pages share a lot of boilerplate
  vocabulary, which hurts BM25.

Limits: the concept and how-to sets are small and hand-written; the duplicate set only covers
Q&A results.

## Run it yourself

```bash
git clone https://github.com/rrjabir/priori.git && cd priori
pip install -r requirements-pipeline.txt

# 1. collect data (about 30–60 minutes, mostly polite waiting between requests)
cd pipeline
python fetch_arxiv.py
python fetch_stackexchange.py
python fetch_wikipedia.py
python fetch_docs.py
python build_index.py          # SQLite + embeddings into data/index/
cd ..

# 2. evaluate and test
python eval/evaluate.py
pytest -q

# 3. run the app on http://localhost:8000
cd app && uvicorn main:app --port 8000
```

The API is documented at `/api/docs`. Example:
`GET /api/search?q=ridge%20vs%20lasso&type=qa&mode=hybrid`

## Deploy

The app runs in Docker on [Render](https://render.com)'s free plan, using the
[`render.yaml`](render.yaml) blueprint. The prebuilt index (SQLite + embeddings, ~250 MB) is too big for
GitHub, so it lives in a public Hugging Face dataset repo and is downloaded when the image is built:

```bash
hf auth login
python deploy/deploy_hf.py --user <your-hf-username> --index-only   # upload data/index to the Hub
```

Then in Render: **New → Blueprint →** pick this repository **→ Apply**. The free plan sleeps after
15 minutes without traffic, so the first request after a pause takes about a minute.

## Project layout

```
pipeline/   data collectors (arXiv, Stack Exchange, Wikipedia, docs) and the index builder
app/        search engine core (search.py), FastAPI server (main.py), web UI (static/)
eval/       evaluation script and results
tests/      unit tests for the search core
deploy/     uploads the index to the Hugging Face Hub
Dockerfile  container for Render (or any Docker host)
render.yaml Render blueprint
```

## Data and licenses

- Paper metadata from [arXiv](https://arxiv.org) (CC0). Thank you to arXiv for use of its open access interoperability.
- Q&A from [Stack Exchange](https://stackexchange.com) and summaries from [Wikipedia](https://en.wikipedia.org),
  licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Every result links to the original
  and Stack Exchange results credit the author.
- Documentation from scikit-learn, pandas, NumPy, SciPy and statsmodels (BSD licenses).
- Code: [MIT](LICENSE).

## Ideas for next steps

- Learning-to-rank on top of the hybrid features, trained on the duplicate pairs
- A cross-encoder re-ranker for the top 20 results
- More sources: CRAN package docs, Papers with Code, textbook glossaries
- Query understanding: recognise LaTeX and formula queries
