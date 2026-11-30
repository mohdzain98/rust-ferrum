# BM25 library comparison: NFCorpus, matched mode (k1 = 1.5, b = 0.75)

**Question:** does the SciFact picture (Lucene-IDF libraries slightly ahead of our Okapi BM25; ours fastest) hold on a second dataset whose test split we had not used?

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md). Adapters: [compare/](../../../../compare/README.md). Raw data in this folder: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `env.json`.

## Setup

- **Data:** BEIR NFCorpus test, 3,633 documents, 323 queries. Relevance is graded (1–2), with many judged documents per query. This test split had not been used before.
- **Inputs:** our `simple-v1` tokens; k1 = 1.5, b = 0.75, top 100.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1, Go 1.27.4, Node 22.21.1, Python 3.11.5.
- **Protocol:**
  - Single thread for every system (bm25x as shipped excepted).
  - 3 index builds, 1 warm-up pass, 5 timed passes; median per query; pass-to-pass spread reported.
  - Memory = median over 5 runs of (build + 1 pass) − load-only.
- **Evaluation:** `python/evaluate.py`; identical-ID and score ≤ 0 hits dropped; trec_eval tie order; checked against pytrec_eval; paired randomization test against ours, Holm-corrected.
- **Provenance:** run `20261130T104749Z` on commit `6ffaeca`, clean tree. All 16 systems in one session. `ours-lucene` (the Lucene variant of ours) was added after seeing SciFact test results; this dataset is its first fresh test.

## Results

| System | Lang | Status | nDCG@10 | recall@10 | p50 ms (pass min–max) | p95 ms (pass min–max) | Index ms | Mem MB |
|---|---|---|---|---|---|---|---|---|
| **ours** (Okapi) | Rust | ok | 0.3061 | 0.1521 | 0.0090 (0.0085–0.0100) | 0.027 (0.025–0.034) | 49.2 | 22.6 |
| **ours-lucene** | Rust | ok | 0.3098 | 0.1520 | **0.0086** (0.0083–0.0094) | **0.025** (0.025–0.031) | 54.4 | 22.3 |
| bm25x (as shipped) | Rust | approx | 0.3105 | 0.1525 | 0.016 | 0.141 | 48.0 ¹ | 52.4 |
| bm25x-1thread | Rust | approx | 0.3105 | 0.1525 | 0.016 | 0.141 | 107.6 | 51.9 |
| bm25s-numba | Python | ok | 0.3098 | 0.1520 | 0.026 | 0.042 | 241.0 | 143.1 |
| okapibm25 | JS | ok | 0.3098 | 0.1520 | 0.062 | 0.719 | 111.5 | 36.8 |
| bm25-rs | Python + Rust | ok | 0.3061 | 0.1521 | 0.091 | 0.233 | 94.7 | 82.1 |
| bm25s | Python | ok | 0.3098 | 0.1520 | 0.101 | 0.145 | 241.2 | 37.4 |
| bm25 crate | Rust | ok | 0.3098 | 0.1520 | 0.114 | 2.271 | 173.2 | **18.8** |
| wink-bm25-text-search | JS | ok | 0.3098 | 0.1520 | 0.165 | 1.559 | 389.1 | 66.3 |
| fast-bm25 | JS | approx | 0.3087 | 0.1516 | 0.175 | 0.489 | 645.0 | 78.2 |
| minisearch | JS | approx | 0.2920 | 0.1391 | 0.239 | 4.101 | 608.3 | 69.9 |
| orama | JS | unverified | 0.1710 | 0.0942 | 0.354 | 12.473 | 701.5 | 95.7 |
| lunr | JS | ok | 0.3098 | 0.1520 | 0.562 | 7.385 | 1,112.5 | 352.2 |
| rank_bm25 (reference) | Python | ok | 0.3061 | 0.1521 | 1.243 | 4.161 | 133.4 | 19.8 |
| bm25-golang | Go | ok | 0.2909 | 0.1412 | 66.551 | 247.496 | **37.7** | 37.7 |

¹ Multi-threaded index build; cannot be configured otherwise.

## Findings

**Quality**
- **Same split as SciFact:**
  - Okapi-ε systems (ours, rank_bm25, bm25-rs): **0.3061**.
  - Lucene-IDF systems (ours-lucene, bm25s ×2, bm25 crate, okapibm25, wink, lunr): **0.3098**.
- **Lucene vs Okapi:** +0.0037 nDCG@10, 42 queries better and 30 worse, raw p = 0.14, **Holm p = 1.0: not significant**. The gap is a third of SciFact's (+0.0127).
- **Exact agreement:**
  - ours = rank_bm25 on all 323 queries (score difference 0.0); bm25-rs within 1.3e-12.
  - ours-lucene = bm25s top 10 on all 323 (max score difference 2.6e-6, float32).
- **Significantly worse than ours** (Holm): bm25-golang −0.015 (p = 0.0015), minisearch −0.014 (p = 0.0026), orama −0.135 (p = 0.0015).

**Speed and cost**
- **Fastest:** ours-lucene and ours on both p50 and p95; their pass ranges don't overlap any other library's.
  - The nearest, bm25x, is 1.8× slower at p50 and 5× slower at p95.
  - bm25s-numba is 3× slower at p50 here, so SciFact's p95 near-tie does not repeat.
- **Losses:**
  - Index build: bm25-golang (37.7 ms) and multi-threaded bm25x (48.0 ms) beat ours (49.2 ms).
  - Memory: the bm25 crate (18.8 MB) and rank_bm25 (19.8 MB) use less than ours (22.6 MB).

## Issues

1. **Zero-score hits:** rank_bm25, bm25-rs, bm25s and bm25s-numba return a full top 100 even when fewer documents match, filling it with score-0 documents. 10,564 such hits were dropped by the ranking rule; bm25-golang had 12,455 (zero and negative scores). Metrics are unaffected (non-matching documents carry no rank information), but it is why `dropped_nonpositive` is large here.
2. **Orama** remains `unverified` (see the SciFact notes and the plan, §8).
3. **bm25-golang:** its 5-query time probe projected 416 s; the actual run took 214 s. The probe only guards against multi-hour runs.

**Conclusion:** NFCorpus confirms the direction of SciFact (Lucene IDF ≥ Okapi on our tokens), but not a significant gain, and with a much smaller effect.
