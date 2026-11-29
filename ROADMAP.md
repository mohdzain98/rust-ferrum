# Roadmap

Status: ⏳ planned · 🚧 in progress · ✅ done (all "Done" criteria in `CLAUDE.md` met)

| # | Project | Crate | Status | Plan | Done when | Results |
|---|---------|-------|--------|------|-----------|---------|
| 1 | BM25 with inverted index | `bm25` | 🚧 | [plan](docs/projects/01-bm25.md) | Tests pass; recall@10, nDCG@10, latency for baseline and twist on SciFact | — |
| 2 | Word2Vec | `word2vec` | ⏳ | — | Word-similarity score and training time, incl. unseen words | — |
| 3 | Hybrid search | `hybrid` | ⏳ | — | Comparison table on SciFact; weights tuned on train, reported on test | — |
| 4 | TOC builder | `toc` | ⏳ | — | Heading precision/recall and level accuracy | — |
| 5 | Reranker | `rerank` | ⏳ | — | nDCG@10 and added latency | — |
| 6 | HNSW vector index | `hnsw` | ⏳ | — | Recall vs latency for several ef, with and without filters | — |

## Project 1 milestones

See [docs/projects/01-bm25.md](docs/projects/01-bm25.md#milestones). Baseline done and matches `rank_bm25` exactly; proximity twist next.
