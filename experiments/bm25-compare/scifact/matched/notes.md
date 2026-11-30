# BM25 library comparison: SciFact, matched mode (k1 = 1.5, b = 0.75)

**Question:** given identical tokens, k1, b and top-k, how do our BM25's scores and costs compare with other BM25 libraries in Rust, Python, Go and JavaScript?

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md). Adapters: [compare/](../../../../compare/README.md). Raw data: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `env.json` in this folder.

## Setup

- **Data:** BEIR SciFact test, 5,183 documents, 300 queries.
- **Inputs:** our `simple-v1` tokens; k1 = 1.5, b = 0.75, top 100.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1, Go 1.27.4, Node 22.21.1, Python 3.11.5.
- **Protocol:**
  - Single thread for every system (bm25x as shipped is the one exception, flagged).
  - 3 index builds (median), 1 warm-up pass, then 5 timed passes; each query's latency is the median of the 5; pass-to-pass spread reported.
  - Memory = median over 5 runs of (peak RSS of build + 1 pass) − (peak RSS of a load-only run).
- **Evaluation:** one script, `python/evaluate.py`.
  - Hits whose doc ID equals the query ID, and hits with score ≤ 0, are dropped. None were dropped in this run.
  - Ties are broken trec_eval-style; every run is checked against pytrec_eval.
  - Paired randomization test against ours, Holm-corrected across systems.
- **Provenance:**
  - Run `20261130T100803Z` on commit `a96040e`, clean tree: 14 systems. This is a rerun of the first stage-1 run, which had used uncommitted code.
  - Two systems were added to the same run on commit `9e843e4` (clean):
    - **ours-lucene**, the new Lucene variant of ours;
    - **orama**, after its adapter fix.
  - SciFact test was used before for ours and rank_bm25 (`bm25-baseline`, `bm25-proximity`). **ours-lucene was added after seeing these SciFact results**, so this table is not a fresh test of it; NFCorpus and FiQA are.

## Results

| System | Lang | Status | nDCG@10 | recall@10 | p50 ms (pass min–max) | p95 ms (pass min–max) | Index ms | Memory MB |
|---|---|---|---|---|---|---|---|---|
| **ours** (Okapi) | Rust | ok | 0.6519 | 0.7740 | **0.042** (0.041–0.047) | **0.071** (0.070–0.080) | 63.2 | 32.3 |
| ours-lucene | Rust | ok | 0.6646 | 0.7816 | 0.043 (0.041–0.047) | 0.074 (0.070–0.079) | 65.0 | 32.0 |
| bm25s-numba | Python | ok | 0.6646 | 0.7816 | 0.052 (0.051–0.052) | 0.072 (0.073–0.074) | 331.4 | 154.7 |
| bm25s | Python | ok | 0.6646 | 0.7816 | 0.176 | 0.234 | 350.0 | 48.8 |
| bm25x (as shipped) | Rust | approx | 0.6647 | 0.7849 | 0.205 | 0.236 | 63.5 ¹ | 69.6 |
| bm25x-1thread (patched) | Rust | approx | 0.6647 | 0.7849 | 0.207 | 0.238 | 146.9 | 69.0 |
| bm25-rs | Python + Rust | ok | 0.6519 | 0.7740 | 0.516 | 1.025 | 123.7 | 108.0 |
| fast-bm25 | JS | approx | 0.6666 | 0.7839 | 0.665 | 1.024 | 874.2 | 79.6 |
| okapibm25 | JS | ok | 0.6646 | 0.7816 | 1.058 | 1.130 | 165.4 | 42.6 |
| wink-bm25-text-search | JS | ok | 0.6646 | 0.7816 | 2.825 | 4.953 | 521.2 | 80.7 |
| bm25 crate | Rust | ok | 0.6646 | 0.7816 | 4.445 | 8.410 | 224.6 | **26.0** |
| minisearch | JS | approx | 0.6262 | 0.7557 | 7.086 | 15.909 | 846.3 | 298.2 |
| rank_bm25 (reference) | Python | ok | 0.6519 | 0.7740 | 9.544 | 19.185 | 224.6 | 26.1 |
| lunr | JS | ok | 0.6646 | 0.7816 | 10.834 | 16.542 | 1,529.3 | 961.4 |
| orama | JS | unverified | 0.1576 | 0.2342 | 19.155 | 55.118 | 978.6 | 236.6 |
| bm25-golang | Go | ok | 0.6384 | 0.7623 | 494.6 | 990.8 | **48.5** | 37.0 |

¹ Multi-threaded index build; it cannot be configured otherwise.

"approx" means more than the BM25 variant differs from our setup (see the plan, §1): bm25x counts each query word once; fast-bm25 re-cleans tokens to ASCII; minisearch multiplies scores by the number of matched words. "unverified": orama prefix-matches, stores tf as 1/unique words and boosts multi-word matches (plan, §8).

## Findings

**Quality**
- **Exact agreement:**
  - ours, rank_bm25 and bm25-rs rank identically on all 300 queries; the largest score difference is 2.5e-12 (bm25-rs).
  - ours-lucene equals bm25s's top 10 on all 300 (max score difference 4.1e-6, float32).
- **Lucene IDF group:** ours-lucene, the bm25 crate, bm25s, bm25s-numba, okapibm25, wink and lunr all reach **0.6646** (the bm25 crate 0.6646 to 4 decimals). Against ours they have the same per-query outcome: 24 wins, 17 losses, 259 ties.
  - That's +0.0127 nDCG@10, raw p = 0.017, **Holm p = 0.21: not significant**.
- **Only significant difference:** orama, −0.494 nDCG@10 (Holm p = 0.0015).
- minisearch (−0.026, Holm p = 0.15) and bm25-golang (−0.013, Holm p = 0.48) are lower, but not significantly.

**Speed and cost**
- **Median query:** ours is fastest at 0.042 ms, but its pass range overlaps ours-lucene's. That's 1.2× faster than bm25s-numba, 230× faster than rank_bm25 and 11,900× faster than bm25-golang.
- **p95:** ours (0.071 ms), bm25s-numba (0.072 ms) and ours-lucene (0.074 ms) have overlapping pass ranges: a tie.
- **Where ours loses:**
  - **Index build:** bm25-golang (48.5 ms) builds faster than ours (63.2 ms); multi-threaded bm25x (63.5 ms) ties.
  - **Memory:** the bm25 crate (26.0 MB) and rank_bm25 (26.1 MB) use less than ours (32.3 MB). Ours also stores word positions for the proximity twist.

## Changes since the first run

- **Clean rerun.** The first run (`20261130T083338Z`) used uncommitted code. Its numbers differed by small timing amounts. In it, bm25s-numba's p95 (0.070 ms) was below ours (0.075 ms); in the clean rerun the two overlap.
- **Orama:** the matched adapter used to pass repeated tokens, which inflated Orama's document counts; it scored 0.116. With unique tokens it scores 0.158, still far below the rest. It is marked `unverified` (plan, §8).
- **ours-lucene** added (see Provenance).

## Issues and open questions

1. **Orama 0.158 is probably not its real quality.** Prefix matching (one query's `show` matched 1,841 documents instead of 1,012) and the ×1.5 boost per extra matched word are not switchable in matched mode. The defaults run, with Orama's own tokenizer, will test it.
2. **bm25-golang:**
   - Its IDF uses total occurrences, which costs −0.013 nDCG@10 (not significant).
   - It re-tokenizes the whole corpus for every query word, so it does not scale: on FiQA it was a timeout.
3. **bm25-rs memory:** 108.0 MB against rank_bm25's 26.1 MB, for the same formula. Not explained.
4. **lunr memory:** 961.4 MB with a 1.5 s index build.
5. **fast-bm25's top nDCG (0.6666)** comes with altered tokens, so it isn't like-for-like.
6. **Next stages:** the defaults and tuned modes. NFCorpus and FiQA matched are done; see [bm25-compare/README.md](../../README.md).
