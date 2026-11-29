# rust-ferrum: plan overview

Six retrieval algorithms built from scratch in Rust, one crate each. The aim is to learn Rust by building real things, and to measure every result.

Every project follows the same loop:

1. **Build** the simplest correct version.
2. **Check** it against a known reference.
3. **Twist**: add one idea of your own.
4. **Measure** the baseline and the twist on the same data, in release mode.

Each project gets a detailed implementation plan in [`docs/projects/`](projects/) when it starts. This page is the overview only.

## Projects

| # | Crate | What it does | Checked against | Twist | Rust topics |
|---|-------|--------------|-----------------|-------|-------------|
| 1 | `bm25` | Keyword ranking from term frequency, term rarity and document length | Python `rank_bm25` | Bonus when query words appear close together | structs, `HashMap`, ownership |
| 2 | `word2vec` | Word vectors learned from nearby words | gensim on the same corpus | Character n-grams for unseen words (fastText idea) | slices, math loops, randomness |
| 3 | `hybrid` | Keyword plus vector retrieval | Each retriever alone | Weights that change by query type | traits, modules |
| 4 | `toc` | Table of contents as a tree (Markdown, then PDF) | 20–30 hand-labelled documents | Find sections without headings from topic shifts | enums, trees, recursion |
| 5 | `rerank` | Reorders the top 50 candidates | With and without each signal | The signal combination itself | iterators, sorting |
| 6 | `hnsw` | Approximate nearest-neighbour search on a layered graph | Exact search | Filtered search by document | graphs, `rayon` |

## How they connect

```
bm25 ─────┐
          ├──► hybrid ──► rerank ◄── section titles (toc output, as data)
word2vec ─┘      ▲
                 │
hnsw ────────────┘  (faster vector search)
```

- `bm25` and `word2vec` feed `hybrid`.
- `rerank` improves the `hybrid` results. It takes section titles as input data and does not depend on the `toc` crate.
- `hnsw` replaces exact vector search once the rest works.

**Build order:** bm25 → word2vec → hybrid → toc → rerank → hnsw. `toc` comes before `rerank` so section titles exist when the reranker needs them.

## Data

- **BEIR SciFact** (5,183 abstracts, scientific claims as queries) for `bm25`, `hybrid` and `rerank`.
- **A larger plain-text corpus** for `word2vec`, such as a Wikipedia dump slice or text8. Its scores may trail pretrained models, and that is expected.
- **Structured documents with headings** for `toc` and the section-title signal in `rerank`, because SciFact has no sections.

All data lives in `data/` and stays out of git.

## Shared code

`crates/common` holds what several projects need: the tokenizer, metrics (recall@k, nDCG@k) and dataset loading.

## Ground rules

See [`CLAUDE.md`](../CLAUDE.md) for the full list. In short: no `unsafe`, `Result` instead of `unwrap()` outside tests, fixed random seeds, release-mode benchmarks with hardware recorded, and the algorithm being learned never comes from a crate.
