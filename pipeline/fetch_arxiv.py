"""Collect paper metadata (title, abstract, authors, categories) from the arXiv API.

arXiv metadata is CC0. API terms: at most one request every 3 seconds.
https://info.arxiv.org/help/api/tou.html

Usage: python pipeline/fetch_arxiv.py [--per-category 4000]
"""
from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET

from common import RAW, clean_text, get, write_jsonl

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

CATEGORIES = {
    "stat.ML": "Machine Learning (stat)", "stat.ME": "Methodology", "stat.TH": "Statistics Theory",
    "stat.AP": "Applications", "stat.CO": "Computation", "math.PR": "Probability",
    "math.OC": "Optimization and Control", "math.NA": "Numerical Analysis", "cs.LG": "Machine Learning (cs)",
    "math.ST": "Statistics Theory", "econ.EM": "Econometrics", "q-fin.ST": "Statistical Finance",
}
PAGE = 1000


def parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", NS):
        abs_url = e.findtext("a:id", default="", namespaces=NS)
        arxiv_id = abs_url.rsplit("/abs/", 1)[-1]
        base_id = arxiv_id.split("v")[0] if "v" in arxiv_id.split(".")[-1] else arxiv_id
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        authors = [clean_text(a.findtext("a:name", default="", namespaces=NS)) for a in e.findall("a:author", NS)]
        out.append({
            "id": f"arxiv:{base_id}",
            "type": "paper",
            "source": "arXiv",
            "title": clean_text(e.findtext("a:title", default="", namespaces=NS)),
            "text": clean_text(e.findtext("a:summary", default="", namespaces=NS)),
            "url": f"https://arxiv.org/abs/{base_id}",
            "date": (e.findtext("a:published", default="", namespaces=NS) or "")[:10],
            "tags": cats,
            "score": 0,
            "meta": {"authors": authors[:12], "n_authors": len(authors),
                     "primary": (e.find("arxiv:primary_category", NS).get("term")
                                 if e.find("arxiv:primary_category", NS) is not None else cats[0] if cats else "")},
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=4000)
    args = ap.parse_args()
    docs: dict[str, dict] = {}
    for cat in CATEGORIES:
        got = 0
        for start in range(0, args.per_category, PAGE):
            params = {"search_query": f"cat:{cat}", "start": start, "max_results": PAGE,
                      "sortBy": "submittedDate", "sortOrder": "descending"}
            for attempt in range(3):  # the API sometimes returns an empty page transiently
                r = get(API, params=params, pause=3)
                batch = parse(r.text)
                time.sleep(3.1)
                if batch:
                    break
            for d in batch:
                docs.setdefault(d["id"], d)
            got += len(batch)
            print(f"{cat}: {got} (unique total {len(docs)})", flush=True)
            if len(batch) < PAGE:
                break
    n = write_jsonl(RAW / "arxiv.jsonl", docs.values())
    print(f"Wrote {n} papers to data/raw/arxiv.jsonl")


if __name__ == "__main__":
    main()
