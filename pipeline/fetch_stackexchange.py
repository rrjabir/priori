"""Collect top-voted Q&A threads from Stack Exchange sites via the official API.

Content is CC BY-SA; every result links back to the thread and credits the author.
Without an API key the quota is 300 requests per day per IP, so this script is frugal:
one request returns 100 questions *with* their answers, thanks to a custom filter.

Also collects questions closed as duplicates, which become the evaluation set
(query = duplicate's title, relevant = the original question).

Usage: python pipeline/fetch_stackexchange.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from common import RAW, get, strip_html, write_jsonl

API = "https://api.stackexchange.com/2.3"
DISPLAY = {"stats": "Cross Validated", "math": "Mathematics Stack Exchange",
           "datascience": "Data Science Stack Exchange", "mathoverflow.net": "MathOverflow"}
# Anonymous API users can page at most 25 pages deep, so besides the overall top-voted
# questions we also take the top-voted questions of popular tags.
# (site, tag or None, pages of 100 questions)
QUERIES = [
    ("stats", None, 25),
    *[("stats", t, 4) for t in ["regression", "machine-learning", "hypothesis-testing", "bayesian", "time-series",
                                 "distributions", "mixed-model", "probability", "logistic", "neural-networks",
                                 "r", "statistical-significance"]],
    ("math", None, 25),
    *[("math", t, 4) for t in ["probability", "statistics", "linear-algebra"]],
    ("datascience", None, 20),
    ("mathoverflow.net", None, 15),
    *[("mathoverflow.net", t, 5) for t in ["pr.probability", "st.statistics"]],
]
DUP_PAGES = {"stats": 12, "math": 8, "datascience": 4}
MAX_ANSWERS = 2
ANSWER_CHARS = 1500


def make_filter() -> str:
    include = ";".join([
        "question.body", "question.answers", "question.closed_details", "question.closed_reason",
        "answer.body", "answer.score", "answer.is_accepted", "answer.owner",
    ])
    r = get(f"{API}/filters/create", params={"include": include, "base": "default", "unsafe": "false"})
    return r.json()["items"][0]["filter"]


def call(path: str, params: dict) -> dict:
    data = get(f"{API}{path}", params=params, pause=2, tries=2).json()
    if "backoff" in data:
        print(f"  API asked to back off {data['backoff']}s")
        time.sleep(data["backoff"] + 1)
    time.sleep(0.3)
    return data


def to_doc(q: dict, site: str, display: str) -> dict:
    answers = sorted(q.get("answers", []), key=lambda a: (not a.get("is_accepted"), -a.get("score", 0)))
    ans_text = " ".join(strip_html(a.get("body", ""))[:ANSWER_CHARS] for a in answers[:MAX_ANSWERS])
    body = strip_html(q.get("body", ""))
    owner = (q.get("owner") or {}).get("display_name", "")
    return {
        "id": f"se:{site}:{q['question_id']}",
        "type": "qa",
        "source": display,
        "title": strip_html(q.get("title", "")),
        "text": body,
        "answers": ans_text,
        "url": q.get("link", ""),
        "date": datetime.fromtimestamp(q.get("creation_date", 0), timezone.utc).strftime("%Y-%m-%d"),
        "tags": q.get("tags", []),
        "score": int(q.get("score", 0)),
        "meta": {"answers": q.get("answer_count", 0), "accepted": bool(q.get("accepted_answer_id")),
                 "author": strip_html(owner), "license": "CC BY-SA 4.0"},
    }


def main():
    flt = make_filter()
    docs, quota = {}, None
    for site, tag, pages in QUERIES:
        for page in range(1, min(pages, 25) + 1):
            params = {"site": site, "sort": "votes", "order": "desc", "pagesize": 100, "page": page, "filter": flt}
            if tag:
                params["tagged"] = tag
            try:
                data = call("/questions", params)
            except Exception as e:
                print(f"  stopping {site}/{tag}: {e}")
                break
            for q in data.get("items", []):
                d = to_doc(q, site, DISPLAY[site])
                docs[d["id"]] = d
            quota = data.get("quota_remaining")
            print(f"{site} [{tag or 'top'}] page {page}: total {len(docs)} (quota left {quota})", flush=True)
            if not data.get("has_more") or (quota is not None and quota < 40):
                break
        write_jsonl(RAW / "stackexchange.jsonl", docs.values())  # save as we go

    # Duplicate pairs for evaluation
    pairs = []
    for site, pages in DUP_PAGES.items():
        for page in range(1, pages + 1):
            try:
                data = call("/search/advanced", {"site": site, "closed": "True", "sort": "votes", "order": "desc",
                                                 "pagesize": 100, "page": page, "filter": flt})
            except Exception as e:
                print(f"  stopping dupes {site}: {e}")
                break
            for q in data.get("items", []):
                det = q.get("closed_details") or {}
                if q.get("closed_reason") != "Duplicate" or not det.get("original_questions"):
                    continue
                pairs.append({
                    "query": strip_html(q.get("title", "")),
                    "query_id": f"se:{site}:{q['question_id']}",
                    "relevant": [f"se:{site}:{o['question_id']}" for o in det["original_questions"]],
                })
            print(f"dupes {site} page {page}: {len(pairs)} pairs (quota left {data.get('quota_remaining')})",
                  flush=True)
            if not data.get("has_more"):
                break
    with open(RAW / "se_duplicates.json", "w", encoding="utf-8") as fh:
        json.dump(pairs, fh, ensure_ascii=False, indent=1)
    print(f"Wrote {len(docs)} threads and {len(pairs)} duplicate pairs")


if __name__ == "__main__":
    main()
