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
