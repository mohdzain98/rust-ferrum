# bm25 (package `ferrum-ir-bm25`)

BM25 keyword ranking over an inverted index, written from scratch. Plan: [docs/projects/01-bm25.md](../../docs/projects/01-bm25.md).

## Goal

Rank documents by term frequency, term rarity and document length. Match Python `rank_bm25` exactly, then try a word-proximity bonus.

## How to run

```sh
# one query, human-readable
cargo run --release -p ferrum-ir-bm25 -- query --corpus data/scifact/corpus.jsonl "vitamin D and bone density"

# every query in a file → run file for evaluation
cargo run --release -p ferrum-ir-bm25 -- search --corpus data/scifact/corpus.jsonl \
    --queries data/scifact/queries.test.jsonl --out data/runs/manual/rust-bm25.jsonl

# full benchmark against rank_bm25 (see python/README.md)
cd python && .venv/bin/python run.py
```

`cargo run -p ferrum-ir-bm25 -- --help` lists every flag. Formats: [docs/formats.md](../../docs/formats.md).

## Code tour

Read in this order:
1. `../common/src/tokenizer.rs`: text → tokens (iterators, `&str` vs `String`).
2. `src/index.rs`: the inverted index and BM25 formula (structs, `HashMap`, borrowing).
3. `src/topk.rs`: selecting the best k (sorting floats, closures).
4. `src/main.rs`: the CLI (clap derive, error handling with `?`).
5. `tests/rank_bm25_reference.rs`: how we know the scores are right.

## Results

SciFact test, 300 queries, Apple M1, release build ([details](../../experiments/bm25-baseline/notes.md)):

| System | recall@10 | nDCG@10 | p50 latency | p95 latency | Index build |
|--------|-----------|---------|-------------|-------------|-------------|
| rust-bm25 | 0.7740 | 0.6519 | 39.0 µs | 68.6 µs | 138.2 ms |
| py-rank-bm25 | 0.7740 | 0.6519 | 11,004.1 µs | 21,985.5 µs | 440.5 ms |

Scores are identical to `rank_bm25` (max difference 0.0). The proximity twist is not built yet.

## What failed

Nothing yet.

## What was learned

- Matching a reference bit for bit means copying its quirks: the epsilon floor for negative IDFs, counting repeated query words, and even the order of floating-point operations.
- `f64` has no `Ord` because of NaN; `total_cmp` gives a total order for sorting.
