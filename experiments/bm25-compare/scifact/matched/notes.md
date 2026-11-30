# BM25 library comparison: SciFact, matched mode (stage 1)

**Question:** given identical tokens, k1, b and top-k, how do our BM25's scores and costs compare with other BM25 libraries in Rust, Python, Go and JavaScript?

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md). Adapters: [compare/](../../../../compare/README.md). Raw data: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `env.json` in this folder.

## Setup

- **Data:** BEIR SciFact test, 5,183 documents, 300 queries.
- **Inputs:** our `simple-v1` tokens; k1 = 1.5, b = 0.75, top 100.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1, Go 1.27.4, Node 22.21.1, Python 3.11.5.
- **Protocol:**
  - Single thread for every system (bm25x as shipped is the one exception, flagged).
  - 3 index builds (median), 1 warm-up pass, then 5 timed passes; each query's latency is the median of the 5.
  - Memory = median over 5 runs of (peak RSS of build + 1 pass) − (peak RSS of a load-only run).
- **Evaluation:** one script, `python/evaluate.py`.
  - Hits whose doc ID equals the query ID, and hits with score ≤ 0, are dropped. None were dropped in this run.
  - Ties are broken trec_eval-style; every run is checked against pytrec_eval.
  - Paired randomization test against ours, Holm-corrected across systems.
- **Provenance:**
  - Run `20261130T083338Z`, on uncommitted code (parent commit `9b4293e`).
  - The first session stopped partway through bm25-golang's memory runs. `--resume` kept the finished systems and ran the rest with the same code.
  - SciFact test was used before for ours and rank_bm25 (`bm25-baseline`, `bm25-proximity`).

## Results

| System | Lang | Status | nDCG@10 | recall@10 | p50 ms | p95 ms | Index ms | Memory MB |
|---|---|---|---|---|---|---|---|---|
| **ours** | Rust | ok | 0.6519 | 0.7740 | **0.042** | 0.075 | 65.0 | 32.3 |
| bm25s-numba | Python | ok | 0.6646 | 0.7816 | 0.050 | **0.070** | 352.5 | 153.2 |
| bm25x-1thread (patched) | Rust | approx | 0.6647 | 0.7849 | 0.208 | 0.237 | 148.5 | 69.3 |
| bm25x (as shipped) | Rust | approx | 0.6647 | 0.7849 | 0.212 | 0.246 | 61.3 ¹ | 69.9 |
| bm25s | Python | ok | 0.6646 | 0.7816 | 0.205 | 0.278 | 340.5 | 48.9 |
| bm25-rs | Python + Rust | ok | 0.6519 | 0.7740 | 0.516 | 1.025 | 126.5 | 107.8 |
| fast-bm25 | JS | approx | 0.6666 | 0.7839 | 0.665 | 1.019 | 862.0 | 79.8 |
| okapibm25 | JS | ok | 0.6646 | 0.7816 | 1.069 | 1.144 | 160.6 | 42.6 |
| wink-bm25-text-search | JS | ok | 0.6646 | 0.7816 | 2.753 | 4.800 | 524.9 | 80.7 |
| bm25 crate | Rust | ok | 0.6646 | 0.7816 | 4.736 | 8.953 | 329.7 | **26.1** |
| minisearch | JS | approx | 0.6262 | 0.7557 | 6.909 | 14.927 | 863.4 | 289.1 |
| rank_bm25 (reference) | Python | ok | 0.6519 | 0.7740 | 9.302 | 19.086 | 183.6 | 26.2 |
| lunr | JS | ok | 0.6646 | 0.7816 | 11.541 | 18.096 | 1,493.5 | 960.6 |
| orama | JS | approx | 0.1160 | 0.1719 | 18.870 | 59.082 | 1,809.4 | 290.4 |
| bm25-golang | Go | ok | 0.6384 | 0.7623 | 498.8 | 995.3 | **53.7** | 33.0 |

¹ Multi-threaded index build; it cannot be configured otherwise.

"approx" means more than the BM25 variant differs from our setup (see the plan, §1): bm25x counts each query word once; fast-bm25 re-cleans tokens to ASCII; minisearch multiplies scores by the number of matched words; orama prefix-matches and boosts multi-word matches.

## Findings

**Quality**
- **Exact agreement:** ours, rank_bm25 and bm25-rs rank identically on all 300 queries. The largest score difference is 2.6e-12 (bm25-rs).
- **Lucene IDF group:** the six libraries using the Lucene IDF (bm25 crate, bm25s, bm25s-numba, okapibm25, wink, lunr) all reach **0.6646**, with the same per-query outcome against ours: 24 wins, 17 losses, 259 ties.
  - That's +0.0127 nDCG@10, raw p = 0.017, **Holm p = 0.19: not significant**.
  - Ours (rank_bm25's Okapi + ε) is slightly behind on SciFact, but the gap is not established.
- **Only significant difference:** orama, −0.536 nDCG@10 (Holm p = 0.0014).

**Speed and cost**
- **Median query:** ours is the fastest at 0.042 ms. That's 220× faster than rank_bm25 and 11,800× faster than bm25-golang.
- **Where ours loses:**
  - **p95:** bm25s-numba 0.070 ms against our 0.075 ms (its p50 is 1.18× ours).
  - **Index build:** bm25-golang (53.7 ms) and multi-threaded bm25x (61.3 ms) build faster than ours (65.0 ms).
  - **Memory:** the bm25 crate (26.1 MB) and rank_bm25 (26.2 MB) use less than ours (32.3 MB). Ours also stores word positions for the proximity twist.

## Issues and open questions

1. **Orama 0.116 is probably not its real quality.**
   - In matched mode it prefix-matches each word (one query's `show` matched 1,841 documents instead of 1,012) and multiplies the score by 1.5 per extra matched word.
   - Not yet shown to explain the whole drop. The defaults run, with Orama's own tokenizer, will test it.
2. **bm25-golang:**
   - Its IDF uses total occurrences, which costs −0.013 nDCG@10 (not significant).
   - It re-tokenizes the whole corpus for every query word: one unknown word costs 42.7 ms.
   - The duration of its timing run was not recorded, because the session stopped.
3. **bm25-rs memory:** 107.8 MB against rank_bm25's 26.2 MB, for the same formula. Not explained yet.
4. **lunr memory:** 960.6 MB with a 1.5 s index build.
5. **fast-bm25's top nDCG (0.6666)** comes with altered tokens, so it isn't like-for-like.
6. **Re-run needed:** the run must be repeated on committed code for clean provenance.
7. **Next stages:** NFCorpus, FiQA and ArguAna (matched), then the defaults and tuned modes.
