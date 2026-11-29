# bm25-baseline

**Question:** does the Rust BM25 reproduce Python `rank_bm25` exactly, and how fast is it?

**Command:** `make run` (run `20261129T105943Z`)

## Setup

- Dataset: BEIR SciFact test split, 5,183 documents, 300 queries, 339 qrels. Zip SHA-256 `536e1444…0165` (see `data/scifact/manifest.json`).
- Parameters: k1 = 1.5, b = 0.75, epsilon = 0.25, top 100 kept, metrics at 10.
- Tokenizer: `simple-v1`. Rust and Python outputs were identical on all 5,183 documents and 300 queries.
- Hardware: Apple M1, 8 cores, 17.2 GB RAM, macOS 26.5.2; rustc 1.100.1; Python 3.11.5; rank-bm25 0.2.2; numpy 2.4.6 (`env.json`).
- Rust built in release mode. Each system ran once, single-threaded.
- Code: commit `9de99db`, clean working tree (`env.json`).

## Results

| System | recall@10 | nDCG@10 | p50 latency | p95 latency | Index build |
|--------|-----------|---------|-------------|-------------|-------------|
| rust-bm25 | 0.7740 | 0.6519 | 39.0 µs | 68.6 µs | 138.2 ms |
| py-rank-bm25 | 0.7740 | 0.6519 | 11,004.1 µs | 21,985.5 µs | 440.5 ms |

Score check (`score_check.json`): over every shared (query, document) pair, the largest score difference is **0.0**. The top 10 is identical for 300 out of 300 queries.

Our metrics agree with `pytrec_eval` to within 1e-9 (checked inside `evaluate.py`).

## Reading the numbers

- The two systems produce bit-identical scores. That happens because the Rust code copies `rank_bm25`'s arithmetic order and its IDF summation order.
- nDCG@10 of 0.652 is close to the published BEIR BM25 result for SciFact (about 0.665, from Elasticsearch with a different analyzer). That suggests no scoring bug.
- Rust is about 280× faster per query at the median. Most of the gap comes from `rank_bm25` scoring every document for every query term in Python. The Rust index only touches documents that contain a query term. These latencies are single runs, not a statistical benchmark.

## What failed

Nothing yet.
