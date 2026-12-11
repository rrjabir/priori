"""Crawl the official documentation of core data-science libraries.

A small polite crawler: it obeys robots.txt, stays inside each site's allowed URL prefixes,
uses a few connections per site, and splits long pages into sections so a result can link
straight to the right heading (url#anchor). All these projects use permissive licenses (BSD).

Usage: python pipeline/fetch_docs.py [--max-pages 2500]
"""
from __future__ import annotations

import argparse
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from common import RAW, USER_AGENT, clean_text, get, write_jsonl

SITES = {
    "scikit-learn": {
        "start": ["https://scikit-learn.org/stable/user_guide.html", "https://scikit-learn.org/stable/api/index.html"],
        "allow": ["https://scikit-learn.org/stable/modules/", "https://scikit-learn.org/stable/api/",
                  "https://scikit-learn.org/stable/user_guide.html"],
    },
    "pandas": {
        "start": ["https://pandas.pydata.org/docs/user_guide/index.html", "https://pandas.pydata.org/docs/reference/index.html"],
        "allow": ["https://pandas.pydata.org/docs/user_guide/", "https://pandas.pydata.org/docs/reference/"],
    },
    "NumPy": {
        "start": ["https://numpy.org/doc/stable/user/index.html", "https://numpy.org/doc/stable/reference/index.html"],
        "allow": ["https://numpy.org/doc/stable/user/", "https://numpy.org/doc/stable/reference/"],
    },
    "SciPy": {
        "start": ["https://docs.scipy.org/doc/scipy/tutorial/index.html", "https://docs.scipy.org/doc/scipy/reference/stats.html",
                  "https://docs.scipy.org/doc/scipy/reference/index.html"],
        "allow": ["https://docs.scipy.org/doc/scipy/tutorial/", "https://docs.scipy.org/doc/scipy/reference/"],
    },
    "statsmodels": {
        "start": ["https://www.statsmodels.org/stable/user-guide.html", "https://www.statsmodels.org/stable/api.html"],
        "allow": ["https://www.statsmodels.org/stable/"],
        "deny": ["https://www.statsmodels.org/stable/_modules/", "https://www.statsmodels.org/stable/examples/notebooks/",
                 "https://www.statsmodels.org/stable/release/", "https://www.statsmodels.org/stable/dev/"],
    },
}
SKIP_EXT = re.compile(r"\.(png|jpg|jpeg|gif|svg|pdf|zip|gz|ipynb|py|txt|css|js|json|xml)$", re.I)
WORKERS = 3
SECTION_CHARS = 4000


def robots_for(url: str) -> robotparser.RobotFileParser:
    rp = robotparser.RobotFileParser()
    root = f"{urlparse(url).scheme}://{urlparse(url).netloc}/robots.txt"
    try:
        rp.parse(get(root, tries=2).text.splitlines())
    except Exception:
        rp.parse([])
    return rp


def extract(url: str, html: str, lib: str) -> tuple[list[dict], list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    links = [urldefrag(urljoin(url, a["href"]))[0] for a in soup.find_all("a", href=True)]
    main = soup.select_one("article.bd-article") or soup.select_one("div[role=main]") or soup.find("main") or soup.body
    if main is None:
        return [], links
    for t in main.select("script, style, nav, footer, .headerlink, .prev-next-area, .bd-sidebar, .toctree-wrapper"):
        t.decompose()
    h1 = main.find("h1")
    page_title = clean_text(h1.get_text(" ")).rstrip("#¶ ") if h1 else clean_text(soup.title.string if soup.title else url)
    docs = []
    sections = [s for s in main.find_all("section", id=True) if s.find(["h2"], recursive=False)]
    if len(sections) >= 2 and len(main.get_text()) > 6000:  # long guide page -> one result per h2 section
        for s in sections:
            h = s.find("h2", recursive=False)
            heading = clean_text(h.get_text(" ")).rstrip("#¶ ")
            text = clean_text(s.get_text(" "))
            if len(text) > 150:
                docs.append({"title": f"{page_title} › {heading}", "text": text[:SECTION_CHARS],
                             "url": f"{url}#{s['id']}"})
    else:
        text = clean_text(main.get_text(" "))
        if len(text) > 150:
            docs.append({"title": page_title, "text": text[:SECTION_CHARS], "url": url})
    for d in docs:
        d.update({"id": f"docs:{lib}:{d['url']}", "type": "docs", "source": lib, "date": "", "tags": [lib],
                  "score": 0, "meta": {}})
    return docs, links


def crawl(lib: str, cfg: dict, max_pages: int) -> list[dict]:
    rp = robots_for(cfg["start"][0])
    allow, deny = cfg["allow"], cfg.get("deny", [])
    ok = lambda u: (any(u.startswith(a) for a in allow) and not any(u.startswith(d) for d in deny)
                    and not SKIP_EXT.search(urlparse(u).path) and rp.can_fetch(USER_AGENT, u))
    seen, queue, docs, lock = set(cfg["start"]), list(cfg["start"]), [], threading.Lock()

    def fetch(u):
        try:
            r = get(u, tries=2)
            if "text/html" not in r.headers.get("content-type", ""):
                return [], []
            return extract(r.url, r.text, lib)
        except Exception as e:
            print(f"  {lib}: skip {u} ({e})")
            return [], []

    with ThreadPoolExecutor(WORKERS) as pool:
        while queue and len(seen) <= max_pages:
            batch, queue = queue[:WORKERS * 4], queue[WORKERS * 4:]
            for new_docs, links in pool.map(fetch, batch):
                with lock:
                    docs.extend(new_docs)
                    for l in links:
                        if l not in seen and ok(l) and len(seen) < max_pages:
                            seen.add(l)
                            queue.append(l)
            if len(seen) % 200 < WORKERS * 4:
                print(f"{lib}: {len(seen)} pages queued, {len(docs)} sections", flush=True)
    print(f"{lib}: done — {len(docs)} sections from {len(seen)} pages", flush=True)
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=2500)
    args = ap.parse_args()
    with ThreadPoolExecutor(len(SITES)) as pool:  # sites in parallel, a few connections each
        results = list(pool.map(lambda kv: crawl(kv[0], kv[1], args.max_pages), SITES.items()))
    docs = {d["id"]: d for r in results for d in r}
    n = write_jsonl(RAW / "docs.jsonl", docs.values())
    print(f"Wrote {n} documentation sections")


if __name__ == "__main__":
    main()
