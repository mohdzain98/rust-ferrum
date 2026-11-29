# bm25 (package `ferrum-ir-bm25`)

BM25 keyword ranking over an inverted index, written from scratch. Plan: [docs/projects/01-bm25.md](../../docs/projects/01-bm25.md).

**Outcome:** BM25 from scratch in Rust, matching `rank_bm25` on SciFact quality (bit-identical scores) and roughly 230–280× faster per query, mainly due to the inverted index. A word-proximity bonus showed no significant gain. Evidence: [baseline](../../experiments/bm25-baseline/notes.md), [proximity](../../experiments/bm25-proximity/notes.md), [benchmarks](#benchmarks-criterion).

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
4. `src/proximity.rs`: the twist (two-pointer merge, binary search, a second `impl` block, `pub(crate)`).
5. `src/main.rs`: the CLI (clap derive, `Option`, error handling with `?`).
6. `tests/rank_bm25_reference.rs`: how we know the scores are right.

## Results

SciFact test, 300 queries, Apple M1, release build. Details: [baseline](../../experiments/bm25-baseline/notes.md), [proximity](../../experiments/bm25-proximity/notes.md).

| System | recall@10 | nDCG@10 | p50 latency | p95 latency | Index build |
|--------|-----------|---------|-------------|-------------|-------------|
| rust-bm25 | 0.7740 | 0.6519 | 39.0 µs | 68.6 µs | 138.2 ms |
| py-rank-bm25 | 0.7740 | 0.6519 | 11,004.1 µs | 21,985.5 µs | 440.5 ms |

Scores are identical to `rank_bm25` (max difference 0.0).

Proximity twist, α = 0.05 chosen on train (run `20261129T111740Z`, commit `6ea14ca`):

| System | recall@10 | nDCG@10 | p50 latency | p95 latency |
|--------|-----------|---------|-------------|-------------|
| rust-bm25 | 0.7740 | 0.6519 | 44.2 µs | 171.7 µs* |
| rust-bm25-prox-a0.05 | 0.7740 | 0.6525 | 97.0 µs | 213.4 µs |

\* Outlier: other plain-BM25 runs had p95 64.7–70.3 µs. Single runs; see the notes.

```sh
cargo run --release -p ferrum-ir-bm25 -- query --corpus data/scifact/corpus.jsonl --proximity 0.05 "vitamin D and bone density"
```

## Benchmarks (criterion)

`make bench` runs `benches/search.rs`: all 300 SciFact test queries per iteration (tokenize + score + top 100), repeated with confidence intervals. Apple M1, release build, library code at commit `256bdbd`. A full run takes about 75 s.

| Benchmark | Time per iteration [95% CI] | Mean per query | vs inverted index |
|-----------|-----------------------------|----------------|-------------------|
| Exhaustive, rank_bm25-style (simple baseline) | 745.2 ms [719.6, 770.7] | 2,484 µs | 61.7× slower |
| Inverted index | 12.08 ms [11.95, 12.22] | 40.3 µs | — |
| Inverted index + proximity (α = 0.05) | 32.67 ms [32.07, 33.50] | 108.9 µs | 2.7× slower |

| Index build | Time [95% CI] |
|-------------|---------------|
| Tokenize + build | 125.9 ms [123.1, 129.4] |
| Build only (pre-tokenized) | 64.4 ms [64.1, 64.7] |

- **Exhaustive** is the simple baseline. It uses the same formula, in Rust, but visits every document for every query word, as Python `rank_bm25` does. Before timing, the bench checks it returns exactly the same top 100 as the index on every query.
- The inverted index is ~62× faster than exhaustive scoring in the same language. Most of the gap to Python is therefore the algorithm, not the language.
- Tokenizing is about half the index build time.
- The proximity twist costs 2.7× in mean query time. That is close to the 2.2× median from the single `run.py` pass.

## What failed

- **The proximity bonus.** +0.0006 nDCG@10 on test (p = 0.69, 290 of 300 queries unchanged) for 2.2× the median latency. On train, every α ≥ 0.5 was worse than plain BM25, significantly so from α = 1. The leading hypothesis is that the bonus is not length-normalised and favours long abstracts. See [notes](../../experiments/bm25-proximity/notes.md).

## What was learned

- Matching a reference bit for bit means copying its quirks: the epsilon floor for negative IDFs, counting repeated query words, and even the order of floating-point operations.
- `f64` has no `Ord` because of NaN; `total_cmp` gives a total order for sorting.
- Flat (CSR) storage for positions: one vector per word plus offsets, instead of a small `Vec` per posting.
- A tiny corpus can break assumptions. With few documents the average IDF is negative, so `rank_bm25`'s "floor" is negative too. The bonus clamps its weights at 0.
- Tune on train, report once on test, and test significance per query. The best train α still did nothing on test.
