# rust-ferrum

Retrieval algorithms built from scratch in Rust: keyword search, word vectors, hybrid search, table-of-contents extraction, reranking and approximate nearest-neighbour search.

This is a learning repo. Each algorithm is written by hand, checked against a known reference, extended with one new idea, and measured.

## Roadmap

| # | Project | Crate | Status | Plan |
|---|---------|-------|--------|------|
| 1 | BM25 with inverted index | [`bm25`](crates/bm25) | 🚧 scaffolded | [plan](docs/projects/01-bm25.md) |
| 2 | Word2Vec (skip-gram, negative sampling) | `word2vec` | ⏳ planned | — |
| 3 | Hybrid search (BM25 + vectors) | `hybrid` | ⏳ planned | — |
| 4 | Table-of-contents builder | `toc` | ⏳ planned | — |
| 5 | Reranker | `rerank` | ⏳ planned | — |
| 6 | HNSW vector index | `hnsw` | ⏳ planned | — |

Overview of all projects: [docs/INITIAL_PLAND.md](docs/INITIAL_PLAND.md).

## Headline results

None yet. Numbers will appear here only after they are measured on the stated dataset and hardware.

## Layout

```
rust-ferrum/
├── Cargo.toml        # workspace: members = ["crates/*"]
├── crates/
│   ├── common/       # tokenizer, metrics, data loading
│   └── bm25/         # src/, tests/, benches/
├── docs/
│   ├── INITIAL_PLAND.md   # overview
│   └── projects/          # one implementation plan per project
├── experiments/      # one folder per twist: notes.md, results.csv
└── data/             # datasets, git-ignored
```

Crates are added when their project starts.

## Getting started

Requires Rust 1.85 or newer (edition 2024).

```sh
cargo build
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

Datasets go in `data/`. Download steps are in each project's plan.
