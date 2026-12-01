# Roadmap

Status: ⏳ planned · 🚧 in progress · ✅ done (all "Done" criteria in `CLAUDE.md` met)

| # | Project | Crate | Status | Plan | Done when | Results |
|---|---------|-------|--------|------|-----------|---------|
| 1 | BM25 with inverted index | `bm25` | ✅ | [plan](docs/projects/01-bm25.md) | Tests pass; recall@10, nDCG@10, latency for baseline and twist on SciFact | [baseline](experiments/bm25-baseline/notes.md), [proximity](experiments/bm25-proximity/notes.md) |
| 2 | Word2Vec | `word2vec` | ✅ | [plan](docs/projects/02-word2vec.md) | Word-similarity score and training time, incl. unseen words | [baseline](experiments/word2vec-baseline/notes.md), [n-grams](experiments/word2vec-ngrams/notes.md) |
| 3 | Hybrid search | `hybrid` | ⏳ | — | Comparison table on SciFact; weights tuned on train, reported on test | — |
| 4 | TOC builder | `toc` | ⏳ | — | Heading precision/recall and level accuracy | — |
| 5 | Reranker | `rerank` | ⏳ | — | nDCG@10 and added latency | — |
| 6 | HNSW vector index | `hnsw` | ⏳ | — | Recall vs latency for several ef, with and without filters | — |

## Project 1 milestones

See [docs/projects/01-bm25.md](docs/projects/01-bm25.md#milestones). Done. Baseline matches `rank_bm25` exactly; the proximity twist gave no significant gain (+0.0006 nDCG@10 on test, p = 0.69).

## Project 1b: library comparison

Closed 2026-12-01 after matched mode on SciFact, NFCorpus, FiQA and ArguAna (results: [experiments/bm25-compare/](experiments/bm25-compare/README.md)). Defaults and tuned modes were not run (owner decision). Plan: [docs/projects/01b-bm25-comparison.md](docs/projects/01b-bm25-comparison.md).

## Project 2 milestones

See [docs/projects/02-word2vec.md](docs/projects/02-word2vec.md#milestones). Done. Same quality as gensim on text8 (WordSim-353 ρ 0.680 vs 0.683) with 1.12× faster single-thread training; the character n-gram twist gives held-out words ρ 0.38 (WordSim-353) and 0.32 (SimLex-999) against −0.09 and 0.02 for a mean-vector fallback, while seen-word similarity drops 0.05 and semantic analogies fall from 0.22 to 0.14.
