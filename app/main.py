"""Priori web app: a FastAPI server with a JSON search API and a single-page UI."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from search import SearchEngine

HERE = Path(__file__).resolve().parent
INDEX_DIR = Path(os.environ.get("PRIORI_INDEX", HERE.parent / "data" / "index"))

app = FastAPI(title="Priori", description="Search for statisticians, data scientists and mathematicians.",
              docs_url="/api/docs", redoc_url=None)
engine = SearchEngine(INDEX_DIR)
engine.search("warm up the embedding model")  # load the model before the first visitor arrives


@app.get("/api/search")
def api_search(q: str = Query("", max_length=300), type: str | None = None, mode: str = "hybrid",
               page: int = Query(1, ge=1, le=10), per_page: int = Query(10, ge=1, le=50)):
    return engine.search(q, mode=mode, type_=type, page=page, per_page=per_page)


@app.get("/api/info")
def api_info():
    return engine.stats()


@app.get("/healthz")
def health():
    return JSONResponse({"ok": True})


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")
