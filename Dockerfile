# Priori — container for Render (or any Docker host). Listens on $PORT (default 7860).
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    PRIORI_INDEX=/home/user/app/data/index \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# The prebuilt index (SQLite + embeddings) lives in a Hugging Face dataset repo.
ARG INDEX_REPO=rrjabir/priori-index
RUN python -c "import os; from huggingface_hub import snapshot_download; \
snapshot_download(repo_id=os.environ.get('INDEX_REPO') or '${INDEX_REPO}', repo_type='dataset', local_dir='data/index')"
# Download the embedding model at build time so the first search is fast.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY --chown=user app ./app
WORKDIR /home/user/app/app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
