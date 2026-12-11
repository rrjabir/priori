"""Shared helpers for the data collectors."""
from __future__ import annotations

import json
import re
import time
from html import unescape
from pathlib import Path
from typing import Iterable

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# A generic, honest user agent. Wikipedia and arXiv ask bots to identify themselves.
USER_AGENT = "PrioriSearchBot/0.1 (open-source educational search engine; polite crawler)"

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


def get(url: str, *, params=None, tries: int = 4, pause: float = 1.0, **kw) -> requests.Response:
    """GET with retries and exponential back-off."""
    for attempt in range(tries):
        retry_after = None
        try:
            r = session.get(url, params=params, timeout=60, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                raise requests.HTTPError(f"{r.status_code} for {r.url[:120]}")
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == tries - 1:
                raise
            wait = pause * (2 ** attempt) * 3
            if retry_after and retry_after.isdigit():
                wait = max(wait, int(retry_after) + 1)
            print(f"  retry in {wait:.0f}s ({e})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def clean_text(s: str | None) -> str:
    """Collapse whitespace and unescape HTML entities."""
    if not s:
        return ""
    return re.sub(r"\s+", " ", unescape(s)).strip()


def strip_html(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html or "", "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    return clean_text(soup.get_text(" "))


def write_jsonl(path: Path, docs: Iterable[dict]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# Document schema used everywhere:
# {
#   "id": "arxiv:2401.01234",     unique, prefixed by source
#   "type": "paper" | "qa" | "concept" | "docs",
#   "source": "arXiv" | "Cross Validated" | "Wikipedia" | "scikit-learn" | ...,
#   "title": str, "text": str, "url": str,
#   "date": "YYYY-MM-DD" | "", "tags": [str], "score": int,
#   "meta": {...}                  source-specific extras (authors, answer count…)
# }
