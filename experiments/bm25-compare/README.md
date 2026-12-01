# BM25 library comparison (project 1b)

**Question:** given the same tokens and parameters, how does our from-scratch Rust BM25 compare with established BM25 libraries in Rust, Python, Go and JavaScript, on ranking quality, query latency, index build time and memory?

**Plan:** [docs/projects/01b-bm25-comparison.md](../../docs/projects/01b-bm25-comparison.md). Adapters: [compare/](../../compare/README.md). Runner: `python/compare.py`. Scoring: `python/evaluate.py`.

**Status:** matched mode done on all four planned datasets. Defaults mode (each library's own tokenizer) and tuned mode are not started.

## Runs

| Dataset | Docs / queries | k1, b | Systems | Notes |
|---|---|---|---|---|
| SciFact | 5,183 / 300 | 1.5, 0.75 | 16 | [scifact/matched](scifact/matched/notes.md) |
| NFCorpus | 3,633 / 323 | 1.5, 0.75 | 16 | [nfcorpus/matched](nfcorpus/matched/notes.md) |
| FiQA | 57,638 / 648 | 1.5, 0.75 | 14 ok, 1 timeout, 1 failed | [fiqa/matched](fiqa/matched/notes.md) |
| ArguAna | 8,674 / 1,406 (194-word queries) | 1.5, 0.75 | 14 ok, 1 timeout, 1 failed | [arguana/matched](arguana/matched/notes.md) |
| SciFact | 5,183 / 300 | 1.2, 0.75 | 13 incl. Tantivy | [scifact/matched-k1.2-b0.75](scifact/matched-k1.2-b0.75/notes.md) |
| NFCorpus | 3,633 / 323 | 1.2, 0.75 | 13 incl. Tantivy | [nfcorpus/matched-k1.2-b0.75](nfcorpus/matched-k1.2-b0.75/notes.md) |

TREC-COVID was left out (owner's decision). PISA was assessed and left out (plan, §10).

**Matched mode:**
- Every system gets our `simple-v1` tokens, the same k1, b and top 100.
- Single thread, 3 builds, a warm-up pass and 5 timed passes; memory = build + 1 pass − load-only.
- Apple M1, 16 GiB.
- One evaluation script for all systems, with trec_eval tie order and Holm-corrected paired randomization tests against ours.

**Systems:**
- ours (Okapi with ε floor, as rank_bm25) and **ours-lucene** (`--variant lucene`);
- Rust: bm25 crate, bm25x (as shipped and single-thread), Tantivy 0.27 (k1 = 1.2 only, because its k1 and b are fixed);
- Python: rank_bm25 (reference), bm25-rs, bm25s, bm25s-numba;
- Go: bm25-golang;
- JavaScript: okapibm25, wink-bm25-text-search, lunr, fast-bm25, minisearch, orama.

## Headline results

| | SciFact k1 1.5 | NFCorpus k1 1.5 | FiQA k1 1.5 | ArguAna k1 1.5 | SciFact k1 1.2 | NFCorpus k1 1.2 |
|---|---|---|---|---|---|---|
| ours (Okapi), nDCG@10 | 0.6519 | 0.3061 | 0.2168 | 0.3845 | 0.6539 | 0.3041 |
| Lucene-IDF group, nDCG@10 | 0.6646 | 0.3098 | 0.2337 | 0.4623 | 0.6634 | 0.3059 |
| Lucene − Okapi (Holm p) | +0.013 (0.21) | +0.004 (1.0) | **+0.017 (0.003)** | **+0.078 (0.001)** | +0.010 (0.54) | +0.002 (1.0) |
| Tantivy, nDCG@10 | — | — | — | — | 0.6619 | 0.3071 |
| Fastest p50 | ours 0.042 ms | ours-lucene 0.009 ms | **bm25s-numba 0.214 ms** | **bm25s-numba 0.463 ms** | ours-lucene 0.037 ms | ours-lucene 0.008 ms |
| ours-lucene p50 | 0.043 ms | 0.009 ms | 0.390 ms | 0.949 ms | 0.037 ms | 0.008 ms |
| Fastest index build | bm25-golang 48.5 ms | bm25-golang 37.7 ms | ours-lucene 378 ms | ours-lucene 75.0 ms | bm25x (multi-thread) 64.2 ms | ours-lucene 47.8 ms |
| Least memory | bm25 crate 26.0 MB | bm25 crate 18.8 MB | bm25 crate 142.6 MB | bm25 crate 30.7 MB | bm25 crate, rank_bm25 26.0 MB | bm25 crate 18.8 MB |

## Findings

**Correctness**
- **ours = rank_bm25** on every query of every dataset (score difference 0.0). bm25-rs agrees within 3e-10.
- **Identical-ID rule:** on ArguAna it dropped exactly 1,298 hits per system, one for each query that is also a corpus document; on the other datasets, none.
- **ours-lucene = bm25s** on every top 10 (float32 differences up to 6e-6; 6e-4 on ArguAna, whose scores reach about 1,500).
- **Tantivy:** every top-10 difference from bm25s is explained by its 1-byte document-length rounding. With exact lengths the recomputation equals bm25s on every query. NFCorpus had 3 remaining near-tie swaps (score difference about 1e-6).

**Quality: Lucene IDF vs our Okapi default**
- The Lucene group is ahead on all six runs, and the gap grows with query length:
  - SciFact and NFCorpus: small, not significant;
  - FiQA (question-style queries): +0.017 nDCG@10, Holm p = 0.003;
  - **ArguAna (194-word queries): +0.078, Holm p = 0.001.**
- Hypothesis, not tested: Okapi's ε floor gives very common words a positive weight, counted again for every repeat; Lucene IDF gives them almost nothing.
- **Caveat:** ours-lucene was added after seeing SciFact test results, so only NFCorpus, FiQA and ArguAna test it fresh.

**Speed**
- **Up to 5K documents with short queries:** ours or ours-lucene has the fastest median query on every run. Their pass ranges don't overlap any other library's, except bm25s-numba's at p95 on SciFact.
- **On FiQA (57.6K documents) the lead is lost:** bm25s-numba is 1.8× faster at p50 and 1.6× faster at p95. Our query cost grows with corpus size because each query scores into an array covering every document and scans all of it (likely cause, not profiled). bm25s precomputes scores at index time and pays for it there (7.7× our build time on FiQA).
- **On ArguAna (long queries) the lead is also lost:** bm25s-numba is 2.0× faster at p50 and bm25x 2.5× faster at p95. Ours walks a word's postings once per repeat in the query; bm25x counts each distinct word once.
- **Tantivy** is 5.7× (SciFact) and 6.0× (NFCorpus) slower than ours-lucene at p50, including the doc-store ID lookup in its timed queries.

**Losses for ours**
- **Index build:** bm25-golang on SciFact and NFCorpus at k1 1.5; multi-threaded bm25x on SciFact at k1 1.2.
- **Memory:** the bm25 crate and rank_bm25 use less memory on every run. Ours also stores word positions for the proximity twist.
- **Query latency:** bm25s-numba on FiQA and ArguAna, and bm25x at p95 on ArguAna.
- **Quality:** our Okapi default loses significantly to Lucene IDF on FiQA and ArguAna. ours-lucene closes the gap.

## Failures, timeouts and caveats (kept, not dropped)

- **fast-bm25 failed on FiQA and ArguAna:** it refuses empty documents, and FiQA has 38, ArguAna 1.
- **bm25-golang on FiQA:** a timeout, not run (owner decision). 230 minutes is an **estimate** from a 5-query probe; on NFCorpus the probe overestimated by about 2×.
- **bm25-golang on ArguAna:** timeout; 9.4 h projected for one timed pass (**estimate**).
- **1 timed pass only** (projected over 30 min): Orama on FiQA; rank_bm25, minisearch and Orama on ArguAna.
- **Orama is `unverified`** everywhere: 0.158 on SciFact, 0.171 on NFCorpus, 0.012 on FiQA, 0.100 on ArguAna. Prefix matching and multi-word boosts are built in; the defaults run should show whether it's the adapter or the library.
- **Provenance:**
  - SciFact k1 1.5 and NFCorpus k1 1.5 ran on clean commits.
  - FiQA mixes two commits, recorded per system in `status.csv`.
  - ArguAna: all systems on `9cc8d21`, clean.
  - The k1 1.2 runs used `dd9690f` plus diagnostics committed with these notes.

## Next

1. Defaults mode: each library's own tokenizer and parameters. It will also check Orama.
2. Tuned mode: k1 and b tuned on train queries, reported on test.
3. Profile our query path (FiQA, ArguAna): a score array covering every document versus accumulating only matching documents; merging repeated query words.
4. Test the long-query hypothesis: ours with the ε floor set to 0, or without stop words.
