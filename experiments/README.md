# Experiments

Each experiment answers one question with numbers from commands that were actually run. Failed experiments stay, with a note on why they failed.

## Index

| Folder | Question | Result |
|---|---|---|
| [bm25-baseline/](bm25-baseline/notes.md) | Does our Rust BM25 match `rank_bm25`, and how fast is it? | Bit-identical scores; ~230–280× faster per query |
| [bm25-proximity/](bm25-proximity/notes.md) | Does a word-proximity bonus help BM25 on SciFact? | No: +0.0006 nDCG@10 (p = 0.69) at 2.2× the latency |
| [bm25-compare/](bm25-compare/README.md) | How does our BM25 compare with up to 15 other library configurations (incl. Tantivy) on the same tokens? | Matched mode on SciFact, NFCorpus, FiQA, ArguAna. Identical to rank_bm25. Lucene IDF ahead of our Okapi default on every run; the gap grows with query length (significant on FiQA +0.017 and ArguAna +0.078 nDCG@10). Fastest median query on small corpora with short queries; bm25s-numba is faster on FiQA (1.8×) and ArguAna (2.0×) |
| [word2vec-baseline/](word2vec-baseline/notes.md) | Does our Rust skip-gram match gensim on text8 (same settings, single thread)? | Same quality on WordSim-353 (0.680 vs 0.683), SimLex-999, Rare Words and overall analogies; semantic analogies 0.011 lower (unexplained). Trains 1.12× faster (289 s vs 323 s) |
| [word2vec-ngrams/](word2vec-ngrams/notes.md) | Do character n-grams (fastText) give useful vectors for words never seen in training? | Yes: held-out ρ 0.38 (WordSim-353) and 0.32 (SimLex-999) vs −0.09 and 0.02 for a mean-vector fallback; Rare Words 0.405 on all pairs. Cost: seen-word ρ −0.05 (WS353), semantic analogies 0.22 → 0.14 (syntactic 0.32 → 0.66), 1.6× training time. Close to gensim FastText, 1.22× faster |

## Layout

**Single experiments** live in `<crate>-<tweak>/`, for example `bm25-proximity/`. Each folder holds:

- `notes.md`: the idea, prior work, setup (hardware, dataset, seeds, parameters), what happened and why.
- `results.csv`: the numbers, written by `python/run.py`.
- `per_query.csv`, `significance.csv`, `env.json`: per-query metrics, paired tests and environment.
- Train/test splits get subfolders, e.g. `bm25-proximity/train/` and `bm25-proximity/test/`.

**The library comparison** lives in `bm25-compare/<dataset>/<mode>/`, written by `python/compare.py`:

- `notes.md`: summary, findings, losses and open issues.
- `results.csv`, `per_query.csv`, `significance.csv` (Holm-corrected), `score_check.csv` (agreement with rank_bm25), `status.csv` (ok, approximate, failed, timeout), `env.json`.

Raw run files and the progress of long runs go to `.cache/` (git-ignored), so a stopped run can be resumed with `python/compare.py --resume <run_id>`.
