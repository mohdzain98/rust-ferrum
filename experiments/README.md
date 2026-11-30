# Experiments

Each experiment answers one question with numbers from commands that were actually run. Failed experiments stay, with a note on why they failed.

## Index

| Folder | Question | Result |
|---|---|---|
| [bm25-baseline/](bm25-baseline/notes.md) | Does our Rust BM25 match `rank_bm25`, and how fast is it? | Bit-identical scores; ~230–280× faster per query |
| [bm25-proximity/](bm25-proximity/notes.md) | Does a word-proximity bonus help BM25 on SciFact? | No: +0.0006 nDCG@10 (p = 0.69) at 2.2× the latency |
| [bm25-compare/](bm25-compare/README.md) | How does our BM25 compare with up to 15 other library configurations (incl. Tantivy) on the same tokens? | Matched mode on SciFact, NFCorpus, FiQA. Identical to rank_bm25. Lucene IDF ahead of our Okapi default on every run, significant only on FiQA (+0.017 nDCG@10, Holm p = 0.003). Fastest median query up to 5K docs; on FiQA (57.6K docs) bm25s-numba is 1.8× faster |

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
