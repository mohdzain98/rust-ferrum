# BM25 library comparison: NFCorpus, matched mode at k1 = 1.2, b = 0.75 (with Tantivy)

**Question:** do the SciFact k1 = 1.2 findings with Tantivy repeat on a second dataset? The findings were: Tantivy slightly below the other Lucene libraries because of fieldnorm quantization; every top-10 difference explained; and ours-lucene the fastest.

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md), §9. Raw data in this folder: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `tantivy_check.csv`, `tantivy_check_summary.json`, `env.json`.

## Setup

- **Data:** BEIR NFCorpus test, 3,633 documents, 323 queries.
- **Inputs:** our `simple-v1` tokens; **k1 = 1.2, b = 0.75** (Tantivy's fixed values), top 100.
- **Systems:** the same 13 as on [SciFact k1 = 1.2](../../scifact/matched-k1.2-b0.75/notes.md), with Tantivy set up identically there:
  - Tantivy 0.27.0 with default Cargo features and a single-thread executor;
  - frequencies only; one segment;
  - doc-ID lookup inside the timed query.
- **Protocol and evaluation:** as in stage 1.
- **Provenance:**
  - Run `20261130T173611Z` on commit `dd9690f` plus uncommitted changes: the `tantivy-check` cutoff-gap column and `--skip-timeout`. Both are committed together with these notes.
  - The run was meant to start right after FiQA, but it started about 4 hours late: the wait loop's `pgrep` matched its own command line.
  - ours-lucene was added after seeing SciFact test results.

## Results

| System | Status | nDCG@10 | recall@10 | p50 ms (pass min–max) | p95 ms (pass min–max) | Index ms | Mem MB |
|---|---|---|---|---|---|---|---|
| **ours-lucene** | ok | 0.3059 | 0.1486 | **0.0082** (0.0081–0.0099) | **0.024** (0.024–0.025) | **47.8** | 22.4 |
| ours (Okapi) | ok | 0.3041 | 0.1470 | 0.0090 (0.0087–0.0115) | 0.025 (0.025–0.028) | 52.1 | 22.6 |
| bm25x (as shipped) | approx | 0.3067 | 0.1491 | 0.016 | 0.140 | 52.8 ¹ | 52.6 |
| bm25x-1thread | approx | 0.3067 | 0.1491 | 0.016 | 0.140 | 113.1 | 52.2 |
| bm25s-numba | ok | 0.3059 | 0.1486 | 0.027 | 0.042 | 254.9 | 137.6 |
| **tantivy** | ok | **0.3071** | 0.1487 | 0.049 (0.049–0.051) | 0.133 (0.131–0.137) | 238.2 | 59.9 |
| okapibm25 | ok | 0.3059 | 0.1486 | 0.063 | 0.731 | 114.2 | 36.9 |
| bm25-rs | ok | 0.3041 | 0.1470 | 0.095 | 0.237 | 93.5 | 82.1 |
| bm25s | ok | 0.3059 | 0.1486 | 0.101 | 0.144 | 240.5 | 37.9 |
| bm25 crate | ok | 0.3059 | 0.1486 | 0.117 | 2.294 | 171.8 | **18.8** |
| wink-bm25-text-search | ok | 0.3059 | 0.1486 | 0.162 | 1.638 | 385.4 | 66.4 |
| lunr | ok | 0.3059 | 0.1486 | 0.591 | 5.739 | 1,113.2 | 332.8 |
| rank_bm25 (reference) | ok | 0.3041 | 0.1470 | 1.200 | 4.210 | 151.6 | 19.9 |

¹ Multi-threaded index build; cannot be configured otherwise.

## Tantivy checks (`tantivy_check_summary.json`)

| Check | Result |
|---|---|
| Tantivy score vs recomputation with quantized lengths (f32) | max difference **3.8e-6**: f32 rounding |
| Top 10 vs bm25s | differs on **146 of 323** queries |
| …identical to the quantized recomputation | **143 of 146** |
| …the other 3 (PLAIN-2660, PLAIN-2770, PLAIN-3452) | each is two adjacent documents swapped whose Tantivy scores differ by about **1e-6** (e.g. 9.944345 vs 9.944344): near-ties ordered differently by f32 rounding. These were checked by hand in the run file; the summary counts them as unexplained |
| Exact-length recomputation vs bm25s | top 10 equal on **323 of 323** |
| Top 100 vs exhaustive scoring of every document | identical list on 259, same set on 268; every set difference is an **exact tie at the 100th place** (gap 0.0) |

## Findings

**Quality**
- **At k1 = 1.2, Lucene IDF is barely ahead on NFCorpus:** 0.3059 vs 0.3041 for ours. That's +0.0019, with **31 queries better and 34 worse**, Holm p = 1.0.
- **Tantivy scores highest (0.3071)**, slightly above the other Lucene libraries, also not significant (Holm p = 1.0). On SciFact, quantization lowered Tantivy's score; here it raised it. The rounding of document lengths is noise in both directions, not a systematic loss.
- **Exact agreement:**
  - ours = rank_bm25 = bm25-rs on quality;
  - the Lucene group shares one per-query outcome;
  - bm25x (each query word counted once) is 0.3067.

**Speed and cost**
- **ours-lucene is fastest** on p50, p95 and index build; ours is second on p50 and p95.
- **Tantivy:** p50 0.049 ms, **6.0× ours-lucene**; p95 0.133 ms, 5.5× ours-lucene. That's the same ratio as on SciFact (5.7×), and its time includes the doc-store ID lookup.
- **Losses for ours:**
  - Memory: the bm25 crate (18.8 MB) and rank_bm25 (19.9 MB) use less than ours (22.6 MB).
  - Index build: multi-threaded bm25x (52.8 ms) is essentially tied with ours (52.1 ms).

## Issues

1. Tantivy's latency includes doc-store ID retrieval, so the ratio is not a pure scoring comparison.
2. `tantivy-check` counts near-ties (score difference about 1e-6) as unexplained. A tolerance on the comparison would classify them automatically; the counts above are left as the tool wrote them.
3. FiQA at k1 = 1.2 was not run.
