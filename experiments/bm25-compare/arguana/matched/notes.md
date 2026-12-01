# BM25 library comparison: ArguAna, matched mode (k1 = 1.5, b = 0.75)

**Question:** do the earlier findings hold with very long queries? ArguAna queries are whole arguments, and each one is usually itself a document in the corpus, so this is also the test of the rule that drops a hit with the query's own ID.

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md). Overview: [bm25-compare/README.md](../../README.md). Raw data in this folder: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `env.json`.

## Setup

- **Data:** BEIR ArguAna test, 8,674 documents, 1,406 queries, averaging **194 words per query**.
  - 1,298 queries are themselves corpus documents.
  - There is no train or dev split, so there will be no tuned run.
  - This test split had not been used before.
- **Inputs:** our `simple-v1` tokens; k1 = 1.5, b = 0.75, top 100.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1, Go 1.27.4, Node 22.21.1, Python 3.11.5.
- **Protocol and evaluation:** as on the other datasets:
  - single thread;
  - 3 builds, a warm-up pass and 5 timed passes;
  - 5 memory runs;
  - a 5-query probe; a timing run projected over 30 minutes gets 1 timed pass and 1 memory run, and over 2 hours is a timeout;
  - `python/evaluate.py` with trec_eval tie order; Holm-corrected paired randomization tests against ours.
- **Provenance:** run `20261201T065827Z`, all 16 systems on commit `9cc8d21` with a clean tree, in one session. ours-lucene was added after seeing SciFact test results.

## Results

| System | Lang | Status | nDCG@10 | recall@10 | p50 ms (pass min–max) | p95 ms (pass min–max) | Index ms | Mem MB |
|---|---|---|---|---|---|---|---|---|
| **bm25s-numba** | Python | ok | 0.4623 | 0.7404 | **0.463** (0.463–0.477) | 0.913 (0.903–0.979) | 454.3 | 167.8 |
| bm25x-1thread | Rust | approx | 0.4164 | 0.6878 | 0.646 (0.645–0.653) | **0.783** (0.784–0.806) | 193.8 | 95.9 |
| bm25x (as shipped) | Rust | approx | 0.4164 | 0.6878 | 0.647 (0.647–0.651) | 0.784 (0.787–0.801) | 91.5 ¹ | 96.5 |
| ours (Okapi) | Rust | ok | 0.3845 | 0.6266 | 0.940 (0.936–0.994) | 1.938 (1.938–2.058) | 94.6 | 39.0 |
| ours-lucene | Rust | ok | 0.4623 | 0.7404 | 0.949 (0.945–0.972) | 1.967 (1.947–2.071) | **75.0** | 38.9 |
| bm25s | Python | ok | 0.4623 | 0.7404 | 1.077 | 2.045 | 456.8 | 63.6 |
| okapibm25 | JS | ok | 0.4623 | 0.7404 | 3.04 | 4.20 | 188.4 | 43.2 |
| bm25-rs | Python + Rust | ok | 0.3845 | 0.6266 | 12.80 | 26.21 | 156.8 | 139.1 |
| wink-bm25-text-search | JS | ok | 0.4623 | 0.7404 | 72.77 | 148.06 | 692.3 | 81.8 |
| bm25 crate | Rust | ok | 0.4623 | 0.7404 | 77.25 | 149.90 | 285.2 | **30.7** |
| lunr | JS | ok | 0.4623 | 0.7404 | 129.7 | 196.2 | 1,985.7 | 1,436.6 |
| orama | JS | unverified | 0.0999 | 0.1693 | 264.5 ² | 372.8 ² | 1,246.6 | 329.9 ² |
| rank_bm25 (reference) | Python | ok | 0.3845 | 0.6266 | 285.7 ² | 586.9 ² | 267.2 | 35.2 ² |
| minisearch | JS | approx | 0.2850 | 0.4964 | 298.7 ² | 632.1 ² | 870.5 | 1,756.9 ² |
| bm25-golang | Go | **timeout** | — | — | — | — | — | — |
| fast-bm25 | JS | **failed** | — | — | — | — | — | — |

¹ Multi-threaded index build; cannot be configured otherwise.
² One timed pass and one memory run. The probes projected 52 min (rank_bm25), 57 min (minisearch) and 43 min (orama) for the full timing run.

**Not run or failed (kept):**
- **bm25-golang: timeout.** Its 5-query probe took 79.1 s, which projects **9.4 hours for one timed pass. This is an ESTIMATE.** It re-tokenizes the corpus for every query word, and ArguAna queries have about 194 words.
- **fast-bm25: failed.** `Input text cannot be null or empty`: one document (`training-society-iasihbmubf-pro06a`) has no tokens. Same cause as on FiQA.

## Findings

**Identical-ID rule**
- Exactly **1,298 hits were dropped for every system**, one for each query that is also a corpus document. Every system ranked the query's own document in its top 100, and the rule removed it everywhere. No other dataset dropped any.

**Quality**
- **Lucene IDF is far ahead of our Okapi default:** 0.4623 vs 0.3845.
  - That's **+0.078 nDCG@10**, 481 queries better and 142 worse, **Holm p = 0.0013**.
  - recall@10 is +0.114.
  - It's the largest gap so far: SciFact +0.013 (not significant), NFCorpus +0.004 (not significant), FiQA +0.017 (significant).
- **bm25x (each query word counted once)** is also significantly ahead of ours (+0.032, Holm p = 0.0013), but behind the Lucene group.
- **Why, as a hypothesis (not tested):**
  - Long queries are full of common words.
  - Okapi's ε floor gives words in over half of the documents a small positive weight, and repeated query words add it again.
  - Lucene IDF gives such words almost nothing.
  - A test: rerun ours with the ε floor set to 0, or with stop words removed from the queries.
- **Exact agreement:**
  - ours = rank_bm25 on all 1,406 queries (score difference 0.0); bm25-rs within 2.7e-10.
  - ours-lucene = bm25s top 10 on all 1,406. The largest score difference is 6.0e-4, on scores up to about 1,500: float32 rounding at that size.
- **Significantly worse than ours:** minisearch −0.099 and orama −0.285 (both Holm p = 0.0013).

**Speed and cost**
- **Ours is not fastest with long queries.**
  - bm25s-numba is **2.0×** faster at p50 (0.463 vs 0.940 ms).
  - bm25x is **2.5×** faster at p95 (0.783 vs 1.938 ms).
  - The pass ranges don't overlap.
- **Likely causes, not profiled:**
  - bm25s precomputes scores at index time.
  - bm25x counts each distinct query word once, while ours walks a word's posting list once for every repeat of that word in the query.
  - Ours also fills and scans a score array covering every document for each query.
- **Index build:** ours-lucene (75.0 ms) is fastest, then multi-threaded bm25x (91.5 ms) and ours (94.6 ms).
- **Memory:** the bm25 crate (30.7 MB) and rank_bm25 (35.2 MB) use less than ours (39.0 MB).

## Issues

1. **Orama 0.0999** is still `unverified`, as on every dataset.
2. **Three systems got 1 timed pass** (rank_bm25, minisearch, orama), so they have no pass-to-pass spread.
3. **bm25-golang's 9.4 h** is a projection from 5 queries.
4. The quality explanation (common words in long queries) is a hypothesis; the test above has not been run.
