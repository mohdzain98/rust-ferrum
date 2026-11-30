# BM25 library comparison: FiQA, matched mode (k1 = 1.5, b = 0.75)

**Question:** do the SciFact and NFCorpus findings hold on a corpus 11 times larger than SciFact? The two findings were that Lucene IDF is slightly ahead of our Okapi default (not significantly), and that ours has the fastest median query.

**Plan:** [docs/projects/01b-bm25-comparison.md](../../../../docs/projects/01b-bm25-comparison.md). Adapters: [compare/](../../../../compare/README.md). Raw data in this folder: `results.csv`, `per_query.csv`, `significance.csv`, `score_check.csv`, `status.csv`, `env.json`.

## Setup

- **Data:** BEIR FiQA-2018 test, 57,638 documents, 648 queries. This test split had not been used before.
- **Inputs:** our `simple-v1` tokens; k1 = 1.5, b = 0.75, top 100.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1, Go 1.27.4, Node 22.21.1, Python 3.11.5.
- **Protocol and evaluation:** as on [NFCorpus](../../nfcorpus/matched/notes.md):
  - single thread;
  - 3 builds, then a warm-up pass and 5 timed passes;
  - 5 memory runs;
  - `python/evaluate.py` with trec_eval tie order;
  - paired randomization test against ours, Holm-corrected.
- **Time limit (plan §5):**
  - A 5-query probe projects each system's run time.
  - A timing run projected over 30 minutes gets 1 timed pass and 1 memory run.
  - A run projected over 2 hours is a timeout.
- **Provenance, mixed (per system in `status.csv`):**
  - Run `20261130T105629Z`.
  - 9 systems ran on commit `6ffaeca`: ours, ours-lucene, bm25 crate, bm25x ×2, rank_bm25, bm25-rs, bm25s, bm25s-numba. The tree was clean at the start; it is flagged dirty for the last three because notes were being edited during the run. No adapter or library code changed.
  - The run was paused, then resumed with `--resume` on commit `dd9690f` plus uncommitted changes, for: okapibm25, wink, lunr, fast-bm25, minisearch, orama. The uncommitted part is the `tantivy-check` diagnostic and `--skip-timeout` in `python/compare.py`; neither touches these adapters.
  - ours-lucene was added after seeing SciFact test results.

## Results

| System | Lang | Status | nDCG@10 | recall@10 | p50 ms (pass min–max) | p95 ms (pass min–max) | Index ms | Mem MB |
|---|---|---|---|---|---|---|---|---|
| **bm25s-numba** | Python | ok | 0.2337 | 0.3005 | **0.214** (0.213–0.230) | **0.362** (0.361–0.412) | 2,913.4 | 292.5 |
| ours-lucene | Rust | ok | 0.2337 | 0.3005 | 0.390 (0.381–0.433) | 0.594 (0.580–0.634) | **377.6** | 171.2 |
| ours (Okapi) | Rust | ok | 0.2168 | 0.2780 | 0.401 (0.386–0.573) | 0.609 (0.586–1.006) | 384.8 | 171.6 |
| bm25s | Python | ok | 0.2337 | 0.3005 | 0.781 | 1.111 | 2,733.5 | 292.4 |
| bm25x-1thread | Rust | approx | 0.2318 | 0.2970 | 2.261 | 2.633 | 1,021.3 | 476.7 |
| bm25x (as shipped) | Rust | approx | 0.2318 | 0.2970 | 2.267 | 2.641 | 458.9 ¹ | 478.8 |
| bm25-rs | Python + Rust | ok | 0.2168 | 0.2780 | 7.005 | 10.143 | 912.8 | 740.8 |
| okapibm25 | JS | ok | 0.2337 | 0.3005 | 15.21 | 16.74 | 1,332.0 | 472.0 |
| bm25 crate | Rust | ok | 0.2337 | 0.3005 | 41.55 | 63.01 | 1,691.2 | **142.6** |
| wink-bm25-text-search | JS | ok | 0.2337 | 0.3005 | 56.93 | 103.02 | 3,941.9 | 1,306.3 |
| minisearch | JS | approx | 0.1829 | 0.2287 | 105.2 | 209.1 | 7,520.3 | 1,266.0 |
| rank_bm25 (reference) | Python | ok | 0.2168 | 0.2780 | 119.1 | 211.7 | 1,366.6 | 168.7 |
| lunr | JS | ok | 0.2337 | 0.3005 | 221.9 | 367.7 | 13,709.5 | 2,649.5 |
| orama | JS | unverified | 0.0117 | 0.0195 | 1,101.3 ² | 2,846.9 ² | 9,994.7 | 1,368.8 ² |
| bm25-golang | Go | **timeout** | — | — | — | — | — | — |
| fast-bm25 | JS | **failed** | — | — | — | — | — | — |

¹ Multi-threaded index build; cannot be configured otherwise.
² One timed pass and one memory run: the probe projected 87 minutes for the full timing run.

**Not run or failed (kept, per the plan):**
- **bm25-golang: timeout, not run (owner decision).**
  - Its 5-query probe projected **230 minutes. This is an ESTIMATE, not a measurement.**
  - Its time grows with corpus size times query length, because it re-tokenizes the corpus for every query word (see the SciFact notes).
- **fast-bm25: failed.** The library throws `Input text cannot be null or empty`. FiQA has **38 documents with no tokens at all**: the title and text are both empty in BEIR's data, e.g. IDs 7915, 12229, 14135, 33445, 40982. The other libraries accept them. Skipping these documents would change the corpus for one system only, so the failure is recorded instead.

## Findings

**Quality**
- **Lucene IDF is significantly better than our Okapi default here:** 0.2337 vs 0.2168.
  - That's +0.0169 nDCG@10, 116 queries better and 93 worse, raw p = 0.0003, **Holm p = 0.0033**.
  - recall@10 is +0.022, Holm p = 0.046.
  - This is the first significant result in this direction (SciFact Holm p = 0.21, NFCorpus 1.0). The ε floor in Okapi replaces negative IDF with a small positive value, so very common words like "the" still score. FiQA queries are questions full of such words. This explanation is a hypothesis; it was not tested separately.
- **bm25x (each query word counted once)** is also significantly ahead of ours (+0.0150, Holm p = 0.0056) and close to the Lucene group.
- **Exact agreement:**
  - ours = rank_bm25 on all 648 queries (score difference 0.0); bm25-rs within 5.6e-11.
  - ours-lucene = bm25s top 10 on all 648 (max score difference 3.0e-6, float32).
  - Top-10 agreement with bm25s is identical for okapibm25, 99.7% for the bm25 crate, 99.5% for wink and 98.5% for lunr. Their nDCG@10 still matches bm25s to 4 decimals.
- **Significantly worse than ours:** minisearch −0.034 (Holm p = 0.0013) and orama −0.205 (Holm p = 0.0013).

**Speed and cost**
- **Our speed lead does not hold on FiQA.**
  - bm25s-numba is fastest: p50 0.214 ms, **1.8× faster than ours-lucene** (0.390 ms); p95 0.362 ms, 1.6× faster.
  - Their pass ranges don't overlap, so the difference is not noise.
  - On SciFact (clean rerun), ours was 1.2× faster than bm25s-numba at p50 and level at p95 (0.071 vs 0.072 ms).
  - Why is not measured. A likely cause: for every query, ours allocates a score for each of the 57,638 documents and scans them all for the top k (`crates/bm25/src/index.rs`, `scores` and `search`). bm25s-numba precomputes the scores at index time, which is part of why its index build takes 7.7× longer. Profiling would settle it.
- **Index build:** ours-lucene (377.6 ms) and ours (384.8 ms) are the fastest, ahead of multi-threaded bm25x (458.9 ms). bm25s-numba takes 7.7× longer.
- **Memory:** the bm25 crate (142.6 MB) and rank_bm25 (168.7 MB) use less than ours (171.6 MB). Ours also stores positions for the proximity twist.
- **Wide pass range for ours:** p50 0.386–0.573 ms and p95 0.586–1.006 ms, against ours-lucene's 0.381–0.433 ms. One pass was slow. The median over passes is robust to this, but it is the widest spread among the fast systems.

## Issues

1. **Orama 0.0117** is almost certainly a matching problem, not Orama's real quality. Its notes list prefix matching, a ×1.5 boost per extra matched word, and tf = 1/unique words. On 57K documents, prefix matching makes short query words match many unrelated words. It stays `unverified`; the defaults run with its own tokenizer will tell.
2. **bm25-golang's 230 minutes** is a projection from 5 queries. On NFCorpus, the projection (416 s) overestimated the actual run (214 s) by about 2×.
3. **fast-bm25** cannot index FiQA without changing the corpus.
4. **Mixed provenance** (above): two code versions within one results table.
5. **bm25-rs memory** (740.8 MB, against rank_bm25's 168.7 MB for the same formula) is still unexplained.

**Conclusion:** at 11× SciFact's size, the quality result sharpens (Lucene IDF is now significantly ahead of our Okapi default). The speed result reverses at the top: bm25s-numba beats both of our variants at p50 and p95. Ours keeps the fastest index build.
