"""Publish Priori to Hugging Face: the index as a dataset repo, the app as a Docker Space.

Prerequisite: `hf auth login` (or set HF_TOKEN) with a token that has write access.

Usage: python deploy/deploy_hf.py --user <hf-username> [--index-only] [--space priori] [--dataset priori-index]

Note: Hugging Face now requires a PRO plan for Docker Spaces; with --index-only the app is hosted elsewhere (Render).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: Priori
emoji: 📐
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Search engine for statisticians, data scientists & mathematicians
---

# Priori

A search engine for statistics, data science and mathematics — research papers (arXiv), Q&A threads
(Stack Exchange), concept summaries (Wikipedia) and library documentation, ranked with hybrid
keyword (BM25) + AI embedding search.

Source code: {github}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="your Hugging Face username")
    ap.add_argument("--space", default="priori")
    ap.add_argument("--dataset", default="priori-index")
    ap.add_argument("--github", default="")
    ap.add_argument("--index-only", action="store_true", help="only upload the index (for Render/Docker hosting)")
    args = ap.parse_args()
    api = HfApi()
    ds_id, space_id = f"{args.user}/{args.dataset}", f"{args.user}/{args.space}"

    print(f"Uploading index to dataset {ds_id}")
    api.create_repo(ds_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(repo_id=ds_id, repo_type="dataset", folder_path=str(ROOT / "data" / "index"),
                      commit_message="Update search index")
    if args.index_only:
        print(f"Done: https://huggingface.co/datasets/{ds_id}")
        return

    print(f"Uploading app to space {space_id}")
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space_id, "INDEX_REPO", ds_id)
    with tempfile.TemporaryDirectory() as tmp:
        readme = Path(tmp) / "README.md"
        readme.write_text(SPACE_README.format(github=args.github or "see the GitHub repository"), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md", repo_id=space_id, repo_type="space")
    for f in ("Dockerfile", "requirements.txt"):
        api.upload_file(path_or_fileobj=str(ROOT / f), path_in_repo=f, repo_id=space_id, repo_type="space")
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(ROOT / "app"), path_in_repo="app",
                      ignore_patterns=["__pycache__/*"], commit_message="Deploy app")
    print(f"Done: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
