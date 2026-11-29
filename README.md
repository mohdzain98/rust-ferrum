# rust-ferrum

Retrieval algorithms built from scratch in Rust: keyword search, word vectors, hybrid search, table-of-contents extraction, reranking and approximate nearest-neighbour search.

This is a learning repo. Each algorithm is written by hand, checked against a known reference, extended with one new idea, and measured.

## Roadmap

Full status: [ROADMAP.md](ROADMAP.md).

| # | Project | Crate | Status | Plan |
|---|---------|-------|--------|------|
| 1 | BM25 with inverted index | [`bm25`](crates/bm25) | ✅ done | [plan](docs/projects/01-bm25.md) |
| 2 | Word2Vec (skip-gram, negative sampling) | `word2vec` | ⏳ planned | — |
| 3 | Hybrid search (BM25 + vectors) | `hybrid` | ⏳ planned | — |
| 4 | Table-of-contents builder | `toc` | ⏳ planned | — |
| 5 | Reranker | `rerank` | ⏳ planned | — |
| 6 | HNSW vector index | `hnsw` | ⏳ planned | — |

Overview of all projects: [docs/INITIAL_PLAND.md](docs/INITIAL_PLAND.md).

## Headline results

### Project 1, BM25: outcome

> **BM25 from scratch in Rust, matching `rank_bm25` on SciFact quality and roughly 230–280× faster per query, mainly due to the inverted index. A word-proximity bonus showed no significant gain.**

- **Correct:** scores are bit-identical to Python `rank_bm25` on all 300 test and 809 train queries. nDCG@10 is 0.6519 and recall@10 is 0.7740.
- **Fast:** median query latency is 39–44 µs, against 10.2–11.0 ms for `rank_bm25`. That is 232×, 268× and 282× across three runs.
- **Why fast:** the same exhaustive method in Rust takes 2.48 ms per query (criterion). So the inverted index gives ~62×, and the language roughly 4×.
- **Twist failed:** the proximity bonus gave +0.0006 nDCG@10 on test (p = 0.69) at 2.7× the mean query time.

Where the evidence is:

| What | Where |
|------|-------|
| Baseline run, Rust vs `rank_bm25` | [experiments/bm25-baseline/](experiments/bm25-baseline/notes.md) |
| Proximity twist: train tuning, test result, significance | [experiments/bm25-proximity/](experiments/bm25-proximity/notes.md) |
| Criterion benchmarks, exhaustive baseline | [crates/bm25/README.md](crates/bm25/README.md#benchmarks-criterion) |
| Raw tables: `results.csv`, `per_query.csv`, `significance.csv`, `env.json` | in each `experiments/` folder |

### Details

BEIR SciFact test (300 queries), Apple M1, release build. [Details](experiments/bm25-baseline/notes.md).

| System | nDCG@10 | recall@10 | p50 query latency |
|--------|---------|-----------|-------------------|
| Rust BM25 (this repo) | 0.6519 | 0.7740 | 39.0 µs |
| Python `rank_bm25` | 0.6519 | 0.7740 | 11,004.1 µs |

Rust scores are bit-identical to `rank_bm25` on every query.

| Speed | Python `rank_bm25` | Rust BM25 | Rust is faster by |
|-------|-------------------:|----------:|------------------:|
| p50 query latency | 11.00 ms | 0.039 ms | 282.16× |
| p95 query latency | 21.99 ms | 0.069 ms | 320.49× |
| Index build | 440.5 ms | 138.2 ms | 3.19× |

Single run each, same machine and data (run `20261129T105943Z`). Most of the query gap is algorithmic. `rank_bm25` scores every document for every query word, while the inverted index only visits documents that contain the word. Criterion benchmarks confirm this. The same exhaustive method written in Rust takes 2.48 ms per query, against 40.3 µs for the inverted index (62× slower). So this compares the two implementations, not the two languages in general. [Benchmarks](crates/bm25/README.md#benchmarks-criterion).

**Twist that failed:** a word-proximity bonus (tuned on train) gave +0.0006 nDCG@10 on test (p = 0.69) at 2.2× the median latency. [Write-up](experiments/bm25-proximity/notes.md).

## Layout

```
rust-ferrum/
├── Cargo.toml        # workspace: members = ["crates/*"]
├── crates/
│   ├── common/       # tokenizer, dataset loading
│   └── bm25/         # src/, tests/, benches/
├── ROADMAP.md        # status table
├── docs/
│   ├── INITIAL_PLAND.md   # overview
│   ├── formats.md         # Rust ↔ Python file formats and CLI
│   └── projects/          # one implementation plan per project
├── python/           # harness: data prep, baselines, metrics, runs
├── experiments/      # one folder per twist: notes.md, results.csv
└── data/             # datasets, git-ignored
```

Crates are added when their project starts.

## Getting started

Requires Rust 1.85 or newer (edition 2024) and Python 3.11 or newer.

```sh
make setup    # python/.venv, requirements, git hooks (format + lint on commit, tests on push)
make check    # fmt, clippy -D warnings, ruff, all Rust and Python tests
make run      # download SciFact if needed, run Rust BM25 and rank_bm25, write experiments/bm25-baseline/
make bench    # criterion benchmarks (release), ~75 s
make query Q="vitamin D and bone density"
make          # list every command
```

The algorithms are in Rust. Python is the harness around them: it downloads data, runs reference baselines and scores results. The two sides talk through JSONL/CSV files ([docs/formats.md](docs/formats.md)). See [python/README.md](python/README.md).

Crates are published under the `ferrum-ir-` prefix (`ferrum-ir-bm25`, ...); folders stay short (`crates/bm25`).
