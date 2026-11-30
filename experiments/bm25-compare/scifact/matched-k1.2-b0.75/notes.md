# BM25 library comparison: SciFact, matched mode at k1 = 1.2, b = 0.75 (with Tantivy)

**Question:** where does Tantivy, whose k1 = 1.2 and b = 0.75 are fixed, stand against our BM25 and the other comparable libraries on identical tokens, and can every difference from the other Lucene libraries be explained?

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md), §9. Raw data in this folder: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `tantivy_check.csv`, `tantivy_check_summary.json`, `env.json`.

## Setup

- **Data:** BEIR SciFact test, 5,183 documents, 300 queries.
- **Inputs:** our `simple-v1` tokens; **k1 = 1.2, b = 0.75** (Tantivy's fixed values), top 100.
- **Systems:** the comparable ones, i.e. same tokens and an exact document-frequency Okapi or Lucene formula:
  - ours, ours-lucene, rank_bm25, bm25-rs, bm25s, bm25s-numba, bm25 crate, okapibm25, wink, lunr;
  - bm25x and bm25x-1thread (approximate: each query word counted once);
  - tantivy.
  - Not run here: bm25-golang, fast-bm25, minisearch, orama (see the plan, §9).
- **Tantivy 0.27.0:**
  - Default Cargo features; single-thread search executor.
  - Pre-tokenized documents, indexed with frequencies only.
  - In RAM, one writer thread, 1 GiB writer memory, `NoMergePolicy`. One segment after commit, so no merge was needed.
  - Queries are a built `BooleanQuery`, one `TermQuery` per token.
  - Query timing includes reading each hit's string doc ID from the doc store.
- **Protocol and evaluation:** as in stage 1 (single thread, 3 builds, warm-up, 5 timed passes, 5 memory runs; `python/evaluate.py`, trec_eval ties, Holm).
- **Provenance:**
  - Run `20261130T112709Z` on commit `dd9690f`, clean tree.
  - The summary was regenerated afterwards with an added diagnostic column (cutoff gap) in `tantivy-check`. No system was rerun.
  - SciFact test was already used for earlier stages; ours-lucene was added after seeing those results.

## Results

| System | Status | nDCG@10 | recall@10 | p50 ms (pass min–max) | p95 ms (pass min–max) | Index ms | Mem MB |
|---|---|---|---|---|---|---|---|
| ours (Okapi) | ok | 0.6539 | 0.7757 | 0.038 (0.038–0.040) | 0.070 (0.068–0.075) | 69.7 | 32.1 |
| **ours-lucene** | ok | 0.6634 | 0.7876 | **0.037** (0.037–0.038) | **0.067** (0.067–0.069) | 65.8 | 31.9 |
| bm25s-numba | ok | 0.6634 | 0.7876 | 0.054 (0.054–0.056) | 0.078 (0.079–0.087) | 338.1 | 136.6 |
| bm25s | ok | 0.6634 | 0.7876 | 0.179 | 0.232 | 345.9 | 49.1 |
| bm25x-1thread | approx | 0.6617 | 0.7909 | 0.208 | 0.240 | 149.7 | 69.3 |
| bm25x (as shipped) | approx | 0.6617 | 0.7909 | 0.208 | 0.240 | 64.2 ¹ | 69.6 |
| **tantivy** | ok | 0.6619 | 0.7843 | 0.211 (0.210–0.213) | 0.595 (0.592–0.602) | 320.8 | 74.4 |
| bm25-rs | ok | 0.6539 | 0.7757 | 0.524 | 1.052 | 126.1 | 107.8 |
| okapibm25 | ok | 0.6634 | 0.7876 | 1.077 | 1.160 | 174.6 | 42.5 |
| wink-bm25-text-search | ok | 0.6634 | 0.7876 | 3.469 | 6.295 | 542.8 | 80.8 |
| bm25 crate | ok | 0.6635 | 0.7876 | 4.640 | 8.797 | 237.3 | **26.0** |
| rank_bm25 (reference) | ok | 0.6539 | 0.7757 | 9.640 | 19.556 | 180.3 | 26.0 |
| lunr | ok | 0.6634 | 0.7876 | 11.662 | 17.985 | 1,519.4 | 957.9 |

¹ Multi-threaded index build; cannot be configured otherwise.

## Tantivy checks (`tantivy_check_summary.json`)

| Check | Result |
|---|---|
| Tantivy score vs recomputation with **quantized** lengths (Tantivy's own fieldnorm functions, f32) | max difference **1.5e-5**: f32 rounding |
| Top 10 vs bm25s | differs on **183 of 300** queries |
| …explained by fieldnorm quantization | **183 of 183**: Tantivy equals the quantized recomputation, and the exact-length recomputation equals bm25s on **300 of 300** |
| Tantivy / 2.2 vs bm25s scores | max difference 0.60 (the length rounding; scores divided by 1 + k1) |
| Top 100 vs exhaustive scoring of every document | identical list on 292, same set on 293. The 7 other queries differ only by **exact ties at the 100th place** (gap 0.0); one more differs only in the order of tied documents |
| Repeated query words (`compare/rust/tests/tantivy_repeats.rs`) | a built `BooleanQuery` counts repeats (score × 2, like ours); the `QueryParser` drops them (like bm25x) |

## Findings

**Quality**
- At k1 = 1.2 the Lucene-IDF group reaches **0.6634** and our Okapi default **0.6539**: +0.0095, 24 better / 14 worse, raw p = 0.046, **Holm p = 0.54: not significant**.
- **Tantivy 0.6619:** slightly below the other Lucene libraries, entirely because of fieldnorm quantization (above). Against ours: +0.0079, Holm p = 0.56.
- The bm25 crate (0.6635) differs from bm25s on 1 query in 300 (float32, and words hashed to 32 bits).
- bm25x (0.6617) differs on 61 queries, because it counts each query word once.

**Speed and cost**
- **ours-lucene is fastest on p50 and p95,** and its pass ranges don't overlap any other system's.
- **Tantivy:** p50 0.211 ms, 5.7× ours-lucene; p95 0.595 ms, 9× ours-lucene.
  - Its time includes reading 100 string doc IDs from the compressed doc store; the others map positions to IDs outside the timer. How much of the gap that accounts for was not measured separately.
  - Index build 320.8 ms; 74.4 MB.
- **Losses for ours:**
  - Index build: multi-threaded bm25x (64.2 ms) is faster than ours (69.7 ms) and ours-lucene (65.8 ms).
  - Memory: the bm25 crate and rank_bm25 (26.0 MB) use less than ours (32.1 MB).

## Issues
1. Tantivy's latency includes doc-store ID retrieval (by design), so its speed ratio is not a pure scoring comparison.
2. NFCorpus at k1 = 1.2 repeats the picture: see [its notes](../../nfcorpus/matched-k1.2-b0.75/notes.md). FiQA at k1 = 1.2 was not run.
