# rust-ferrum

Retrieval algorithms built from scratch in Rust: keyword search, word vectors, hybrid search, table-of-contents extraction, reranking and approximate nearest-neighbour search.

This is a learning repo. Each algorithm is written by hand, checked against a known reference, extended with one new idea, and measured.

## Roadmap

Full status: [ROADMAP.md](ROADMAP.md).

| # | Project | Crate | Status | Plan |
|---|---------|-------|--------|------|
| 1 | BM25 with inverted index | [`bm25`](crates/bm25) | ✅ done | [plan](docs/projects/01-bm25.md) |
| 2 | Word2Vec (skip-gram, negative sampling) | [`word2vec`](crates/word2vec) | 🚧 results in, write-up pending | [plan](docs/projects/02-word2vec.md) |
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

### BM25 vs other libraries

Our BM25 against up to 15 library configurations in Rust, Python, Go and JavaScript, on the same tokens, single thread. **Overview: [experiments/bm25-compare/README.md](experiments/bm25-compare/README.md)** · notes: [SciFact](experiments/bm25-compare/scifact/matched/notes.md) · [NFCorpus](experiments/bm25-compare/nfcorpus/matched/notes.md) · [FiQA](experiments/bm25-compare/fiqa/matched/notes.md) · [ArguAna](experiments/bm25-compare/arguana/matched/notes.md) · [SciFact k1 1.2 + Tantivy](experiments/bm25-compare/scifact/matched-k1.2-b0.75/notes.md) · [NFCorpus k1 1.2 + Tantivy](experiments/bm25-compare/nfcorpus/matched-k1.2-b0.75/notes.md) · [plan](docs/projects/01b-bm25-comparison.md).

| | SciFact k1 1.5 | NFCorpus k1 1.5 | FiQA k1 1.5 | ArguAna k1 1.5 | SciFact k1 1.2 | NFCorpus k1 1.2 |
|---|---|---|---|---|---|---|
| ours (Okapi), nDCG@10 | 0.6519 | 0.3061 | 0.2168 | 0.3845 | 0.6539 | 0.3041 |
| Lucene-IDF libraries, nDCG@10 | 0.6646 | 0.3098 | 0.2337 | 0.4623 | 0.6634 | 0.3059 |
| Lucene vs Okapi (Holm p) | +0.013 (0.21) | +0.004 (1.0) | **+0.017 (0.003)** | **+0.078 (0.001)** | +0.010 (0.54) | +0.002 (1.0) |
| Fastest p50 | ours 0.042 ms | ours-lucene 0.009 ms | **bm25s-numba 0.214 ms** (ours-lucene 0.390) | **bm25s-numba 0.463 ms** (ours-lucene 0.949) | ours-lucene 0.037 ms | ours-lucene 0.008 ms |

- **Exact matches:** ours gives the same results as rank_bm25. The optional `--variant lucene` (added after seeing SciFact results) gives the same top 10 as bm25s on every query.
- **Lucene IDF is ahead on every run, and the gap grows with query length**: significant on FiQA and large on ArguAna (194-word queries).
- **Speed:** ours is fastest at p50 on small corpora with short queries. bm25s-numba is faster on FiQA (1.8×, 57.6K documents) and ArguAna (2.0×, long queries); ours still builds the index fastest on both.
- **Losses:** index build (bm25-golang, multi-threaded bm25x), memory (bm25 crate, rank_bm25) and query latency on FiQA and ArguAna (bm25s-numba, bm25x).
- **Tantivy 0.27** (fixed k1 1.2): within 0.002 of the other Lucene libraries. Fieldnorm rounding explains its top-10 differences from bm25s. Its median query is about 6× ours-lucene's, including the doc-ID lookup from its doc store.
- **Kept failures:** fast-bm25 fails on FiQA and ArguAna (empty documents); bm25-golang is a timeout on both (estimated 230 min and 9.4 h); Orama is marked unverified (0.012–0.17 nDCG@10).

### Project 2, word2vec: results

> **Skip-gram word2vec from scratch in Rust, matching gensim's quality on text8 and training 1.12× faster on one core. The twist, character n-grams for unseen words (fastText), works: held-out words get useful vectors, at a cost on seen words.**

text8 (17M words), same settings for every system, single thread, mean over 3 seeds. Details: [crate README](crates/word2vec/README.md).

| Baseline ([notes](experiments/word2vec-baseline/notes.md)) | ours | gensim 4.4.0 |
|---|---|---|
| WordSim-353 ρ | 0.680 | 0.683 |
| SimLex-999 ρ | 0.311 | 0.310 |
| Analogy accuracy | 0.280 | 0.282 |
| Training time | **289 s** | 323 s |

| Twist ([notes](experiments/word2vec-ngrams/notes.md)): 132 test words removed from training | Plain + mean-vector fallback | ours-subword | gensim FastText |
|---|---|---|---|
| Held-out words, WordSim-353 ρ (67 pairs) | −0.09 | **0.38** | 0.40 |
| Held-out words, SimLex-999 ρ (228 pairs) | 0.02 | **0.32** | 0.32 |
| Seen words, WordSim-353 ρ | 0.69 | 0.64 | 0.63 |
| Analogies, semantic / syntactic | 0.22 / 0.32 | 0.14 / **0.66** | 0.14 / 0.66 |
| Training time | 294 s | 470 s | 573 s |

- **Correct where it can be exact:** vocabulary, subsampling and negative-sampling probabilities and n-gram hashes equal gensim's. The training step equals a hand computation and a finite-difference gradient. The same seed gives byte-identical files.
- **Same quality as gensim:** every difference is within the seed-to-seed spread, except semantic analogies on full text8 (−0.011), which did not repeat on the second corpus.
- **The twist's costs:** −0.05 ρ on seen WordSim-353 words, semantic analogies 0.22 → 0.14 (syntactic 0.32 → 0.66), 1.6× training time and about 840 MB of memory.
- **Surprise:** the online training loss rose after epoch 2 while a frozen evaluation loss fell every epoch.

## Layout

```
rust-ferrum/
├── Cargo.toml        # workspace: members = ["crates/*"]
├── crates/
│   ├── common/       # tokenizer, dataset loading
│   ├── bm25/         # src/, tests/, benches/
│   └── word2vec/     # src/, tests/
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

# word2vec (see crates/word2vec/README.md)
cd python && .venv/bin/python prepare_word2vec.py && cd ..          # text8 + evaluation sets
cargo run --release -p ferrum-ir-word2vec -- train --corpus data/word2vec/text8.txt --out data/word2vec/vectors/mine.txt
cargo run --release -p ferrum-ir-word2vec -- neighbors --vectors data/word2vec/vectors/mine.txt --word france
python/.venv/bin/python python/run_word2vec.py                      # ours vs gensim, 3 seeds
make          # list every command
```

The algorithms are in Rust. Python is the harness around them: it downloads data, runs reference baselines and scores results. The two sides talk through JSONL/CSV files ([docs/formats.md](docs/formats.md)). See [python/README.md](python/README.md).

Crates are published under the `ferrum-ir-` prefix (`ferrum-ir-bm25`, ...); folders stay short (`crates/bm25`).
