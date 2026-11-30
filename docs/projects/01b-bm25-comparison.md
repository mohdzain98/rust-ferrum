# Project 1b: comparing our BM25 with other libraries

**Status:** in progress. Plan approved 2026-11-30 and revised the same day (review items 1–7, marked *[rev]*). Stage 1: SciFact matched only, then stop for review.
**Goal:** compare retrieval scores (nDCG@10, recall@10) and costs (query latency, index time, memory) of our Rust BM25 against widely used BM25 libraries in Rust, Python, Go and JavaScript, on the same machine and the same data.

## 1. Libraries

Every package was confirmed on its registry, and its source was read, on 2026-11-30. The variant, tokenizer and default columns come from the source code, not from READMEs.

| Library | Language / runtime | Version | Repository | Variant (IDF; TF) | Default tokenizer | Defaults | Matched run |
|---|---|---|---|---|---|---|---|
| **ours** `ferrum-ir-bm25` | Rust, native | 0.1.0 | this repo | Okapi: `ln(N−n+.5) − ln(n+.5)`, negative IDF → ε·mean IDF | `simple-v1`: lowercase, alphanumeric runs | k1 1.5, b 0.75, ε 0.25 | reference |
| `bm25` | Rust crate, native | 2.3.2 | github.com/Michael-JB/bm25 | Lucene `ln(1 + (N−n+.5)/(n+.5))`; f32 | Unicode segmentation, ASCII folding, stopwords, Snowball stemming | k1 1.2, b 0.75 | ✅ custom `Tokenizer` |
| `bm25x` | Rust crate, native, rayon | 0.3.1 | github.com/lightonai/bm25x | Lucene by default (also Robertson, ATIRE, BM25L, BM25+); f32; repeated query words count once | *[rev]* `BM25::new` uses `UnicodeStem` (lowercase, ASCII folding, Snowball stemming) + stopwords; `Plain` mode (lowercase + alphanumeric split) is opt-in | Lucene, k1 1.5, b 0.75, δ 0.5 | ≈ **approximate** *[rev]*: Plain mode, no stopwords, but repeated query words count once (ours and rank_bm25 count each occurrence). ⚠️ index build uses its own thread pool (§6) |
| `rank_bm25` (reference) | Python, pure | 0.2.2 | github.com/dorianbrown/rank_bm25 | Okapi + ε floor | none (takes token lists) | k1 1.5, b 0.75, ε 0.25 | ✅ |
| `bm25-rs` | Python + Rust (PyO3, rayon) | 1.0.4 | ⚠️ no real repo: metadata points to rank_bm25, contact `maintainers@example.com` | Okapi + ε floor (rank_bm25 port) | whitespace split + lowercase | k1 1.5, b 0.75, ε 0.25 | ✅ tokens joined by spaces |
| `bm25s` | Python + numpy/scipy | 0.3.17 | github.com/xhluca/bm25s | Lucene by default (5 methods); float32 | regex `\b\w\w+\b` (drops 1-char tokens), English stopwords | k1 1.5, b 0.75, numpy backend | ✅ token lists |
| `bm25s` + numba *[rev]* | Python + numba JIT | 0.3.17 + numba | same | same | same | same, `backend="numba"`, `n_threads=1` | ✅ token lists. Separate row in every mode; JIT compiled during warm-up |
| `bm25-golang` | Go | commit `9cf7324` (no tags) | github.com/lenaxia/bm25-golang | Claims to port rank_bm25, but: IDF uses **total occurrences, not document frequency**; no ε floor; words with occurrences ≥ N are **skipped**; TF part lacks the (k1+1) factor (rank-neutral) | none required; README uses `strings.Split(s, " ")` | none (k1, b required); README signature is out of date | ⚠️ same tokens, k1 and b, but a different IDF. Errors on empty documents and empty queries. `GetScores` re-tokenizes the corpus for every query word (expected very slow) |
| `fast-bm25` | Node / TypeScript | 0.0.7 | github.com/patelvivekdev/fast-bm25 | Lucene | lowercase, NFKD + accent stripping, punctuation removed | k1 1.2, b 0.75 | ≈ **approximate** *[rev]*: no tokenizer hook. Its cleaning turns every character outside `a-z0-9`/CJK/Hangul into a space (Greek letters, `µ`, accents) and drops 1-character words (`minLength` 2, set to 1 in matched runs). Float32 scores. `fastbm25` does not exist on npm; this is the nearest package |
| `okapibm25` | Node | 2.2.0 | github.com/FurkanToprak/OkapiBM25 | Lucene | lowercase, ASCII-only word regex | k1 1.2, b 0.75 | ✅ custom tokenizer function |
| `wink-bm25-text-search` | Node | 3.1.2 (last release 2022) | github.com/winkjs/wink-bm25-text-search | Lucene-style (`ln(… + k)`, k = 1); BM25F; frequencies rounded with `toFixed` | none built in; prep tasks required (README uses `wink-nlp-utils`) | k1 1.2, b 0.75, k 1 | ✅ custom prep task. ⚠️ rounding creates ties |
| `minisearch` | Node | 7.2.0 | github.com/lucaong/minisearch | BM25+ (`d` 0.5) | split on whitespace/punctuation, lowercase | k 1.2, **b 0.7**, d 0.5 | ≈ **approximate** *[rev]*: tokens, k1 and b matched; BM25+ stays, and the final score is multiplied by the number of distinct query words matched (`quality`, in `search()`), not switchable |
| `lunr` | Node | 2.3.9 (last release 2020) | github.com/olivernn/lunr.js | IDF `ln(1 + \|x\|)` (never negative) | split on whitespace/hyphen, trimmer, stopwords, stemmer | k1 1.2, b 0.75 | ⚠️ pipeline can be emptied; IDF differs |
| `@orama/orama` | Node | 3.1.18 | github.com/oramasearch/orama | BM25+-like (`d` inside the fraction) | lowercase, stopwords; stemming off | k 1.2, b 0.75, d 0.5 | ≈ **approximate** *[rev]*: tokens, k1 and b matched, but (a) **prefix matching** by default: `cell` also matches `cells`, `cellular`; `exact: true` instead keeps only documents containing *every* query word (AND), so it is not usable; (b) each extra matched query word multiplies the running score by 1.5; (c) BM25+-like `d` stays |

Left out: `flexsearch` (not BM25), and npm packages with negligible use or no recent release, such as `bm25` 0.1.1 (2018). Weekly downloads on 2026-11-30: lunr 9.1M, minisearch 6.2M, orama 1.9M, okapibm25 130k, wink 63k, fast-bm25 12k.

**Matched ≠ identical scores.** Matched means the same tokens, k1, b and top-k. Variant differences (IDF formula, BM25+ `d`, f32) remain and are reported. Only the Okapi-ε libraries (ours, rank_bm25, bm25-rs) are expected to produce identical scores.

## 2. Datasets

BEIR versions, downloaded from the same source as SciFact. Document and query counts are recorded in each `manifest.json` at download time.

| Dataset | Tuning split | Test |
|---|---|---|
| SciFact | train | test |
| NFCorpus | dev | test |
| FiQA-2018 | dev | test |
| ArguAna | **none** (BEIR ships test qrels only) | test. No tuned run; reported as "not tunable" |

Each test split is run **once per mode**. Tuning never touches test.

- **ArguAna identical IDs** *[rev]*: in ArguAna a query is itself a corpus document. Following BEIR (`ignore_identical_ids=True`), any hit whose doc ID equals the query ID is removed before scoring. The rule is applied to every dataset; the number removed is reported per run (expected non-zero only for ArguAna).
- **Prior SciFact test use** *[rev]*: the SciFact test split is not untouched. Our BM25 and rank_bm25 were already run on it at k1 1.5, b 0.75 (`experiments/bm25-baseline`, `bm25-proximity`). Those are the matched-mode settings, so the matched results for these two are a repeat, not a fresh test. No parameter of ours was chosen on SciFact test. NFCorpus, FiQA and ArguAna test splits have not been used.

## 3. Run modes

1. **Matched**
   - Input: our `simple-v1` tokens for corpus and queries, as token lists or as tokens joined by spaces with a whitespace tokenizer.
   - Settings: k1 = 1.5, b = 0.75, top-k = 100.
   - Libraries that can't be matched exactly are marked ⚠️ with the reason.
2. **Defaults**
   - Input: raw text (`title + " " + text`).
   - Settings: each library's own tokenizer and parameters, as installed.
   - Where a library has no default (wink tokenizer, bm25-golang k1/b), the README's example is used and noted.
3. **Tuned**
   - Starts from each library's default tokenizer.
   - Same budget for all: a grid of **24 settings**, k1 ∈ {0.6, 0.9, 1.2, 1.5, 1.8, 2.1} × b ∈ {0.3, 0.5, 0.75, 0.9}.
   - Selected by nDCG@10 on train/dev, then run once on test.
   - Tuning passes are scored for quality only (no latency repeats).
   - Libraries without both knobs are marked "not tunable".

## 4. Measurement

- **Adapters:** one per runtime, in `compare/rust` (unpublished crate), `compare/python`, `compare/go` and `compare/node`.
  - All read the same input files and write the existing run format (`docs/formats.md`).
  - Each times its work **inside** the program: process start and file loading are excluded.
- **Timed regions:**
  - index build;
  - each query: tokenize (defaults/tuned) + score + top 100.
- **Top-100 timing boundary** *[rev]*:
  - A query's clock stops when the library-native top 100 (document positions + scores) exists.
  - Mapping positions to doc IDs and writing JSON are outside the timer.
  - Libraries that return a full score array (rank_bm25, bm25-rs, bm25-golang) need the adapter to select the top 100. It does so inside the timer, using the runtime's usual tool (numpy `argpartition` + sort, Go `sort.Slice`). This cost is part of their latency and noted.
  - Libraries that return every match (minisearch, lunr, orama) are sliced to 100 inside the timer.
- **Warm-up and repeats:**
  - One untimed pass over all queries, then **5 timed passes**.
  - Per-query latency = median of the 5. p50 and p95 are taken over queries and reported in ms.
  - Index build = median of 3 builds.
  - Pass-to-pass spread is reported.
- **Time budget:**
  - If a library needs more than 30 minutes for one dataset × mode, it gets 1 timed pass, marked "reduced repeats".
  - If a single pass would take more than 2 hours, it is recorded as **timeout** and not run.
  - bm25-golang on FiQA is the expected case.
- **Single thread:**
  - Environment: `RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMBA_NUM_THREADS=1`, `GOMAXPROCS=1`.
  - APIs: non-parallel only (no bm25-golang `*Parallel`/`*Batched`, no fast-bm25 workers, bm25s `n_threads=1`).
  - bm25x: see §6.
- **Builds:** cargo `--release`; `go build`; Node production install; Python release wheels, except bm25-rs (§6).
- **Peak memory** *[rev]*:
  - Whole-process peak RSS from `/usr/bin/time -l`, minus the peak of the same program in a load-only mode.
  - Result = index + query memory.
  - Separate invocations from the timing runs: 1 index build + 1 pass over the queries, so repeated builds can't stack up.
  - **5 runs** each of full and load-only; report median (and range) of full − load-only.
  - The load-only mode **imports the same libraries** and loads the same files, then exits before building. Interpreter and library import costs therefore cancel out.
  - Works the same in every language without new Rust crates.
- **Binding overhead (separate table):**
  - per-call time of a one-word query whose word is not in the index;
  - for bm25s, single-query versus batch retrieval latency.
- **Machine:** Apple M1, 8 cores, 16 GiB. Exact versions are recorded in `env.json` per run.

## 5. Evaluation

- **Scoring:** a single script, `python/evaluate.py`, scores every run with nDCG@10 and recall@10, cross-checked against pytrec_eval.
- **Ranking rules** *[rev]*, applied by the evaluator to every run in this order, so libraries are judged the same way:
  1. Drop hits whose doc ID equals the query ID (§2).
  2. Drop hits with score ≤ 0. Documents without any query word score 0 in every variant, and their order would be arbitrary. Negative scores only arise from negative IDFs (e.g. bm25-golang). The count dropped is reported per run.
  3. Order by score descending, then **doc ID descending (string order)**. This is pytrec_eval's (trec_eval's) tie rule, checked on 2026-11-30: tied `a` and `b` rank `b` first. The library's own tie order is ignored, so float32 or rounded scores (bm25s, wink) can't gain or lose from tie order.
  4. Cut to 10 for the metrics. Our metric code must agree with pytrec_eval within 1e-9 on every run, or the evaluator stops.
- **Significance:** each library is compared with ours on the same dataset and mode, using a paired randomization test (10,000 permutations, seed 0) with **Holm–Bonferroni** correction across libraries.
- **Score agreement:** checked against rank_bm25 for the Okapi-ε libraries (max absolute difference, identical top 10).
- **Status table:** every library × dataset × mode is ok / can't be matched / not tunable / failed (with error) / timeout.
- **Losses:** where ours is worse than another library, say so. Cells for runs that never happened stay empty; numbers come only from executed commands.
- **Output:** `experiments/bm25-compare/<dataset>/<mode>/` holds `results.csv`, `per_query.csv`, `significance.csv`, `status.csv` and `env.json`, plus `notes.md` with the summary.

## 6. Decisions

| Question | Decision |
|---|---|
| New dependencies | Approved. Rust `bm25`, `bm25x` (compare crate only); Python `bm25s`, `bm25-rs`; Go `bm25-golang`; npm `fast-bm25`, `okapibm25`, `wink-bm25-text-search` + `wink-nlp-utils`, `minisearch`, `lunr`, `@orama/orama`. All pinned. |
| bm25x thread pool (ignores `RAYON_NUM_THREADS`) | Two rows: as shipped (flagged multi-threaded build), and a local patch to one thread (labelled "patched"). |
| bm25-rs provenance *[rev]* | Build from its sdist (1.0.4), not the prebuilt wheel, in **its own venv** (`python/.venv-bm25rs`). Reviewed 2026-11-30: <br>• Rust source has no `unsafe` and no file, network or process calls. <br>• No `build.rs`; build backend is `maturin` (pinned `>=1.4,<2`). <br>• `build.sh` and the `scripts/` folder are release helpers, not run by the build. <br>• All 42 Cargo.lock entries come from crates.io (pyo3 0.22.6, rayon 1.11.0, ahash 0.8.12, smallvec 1.15.1, string-interner 0.19.0 and their dependencies). <br>• Python files import only the standard library and its own extension. <br>• `pyproject.toml` oddly lists `pytest` and `twine` as *runtime* dependencies. Installed with `--no-deps`, since neither is used at import. |
| bm25x patch | bm25x is Apache-2.0. The patched copy is vendored with its LICENSE and a note of the one change (thread pool size 1). |
| Lucene-IDF option in our crate | Not now. Revisit if the results show the IDF formula explains the quality gap. |

## 7. Order of work

1. Extend `docs/formats.md`: mode, repeated timings, memory, status.
2. Generalise `prepare_data.py` to the four datasets.
3. Adapters for every runtime; **SciFact matched** for all libraries to validate the harness.
4. Matched on NFCorpus, FiQA and ArguAna.
5. Defaults, then tuned.
6. Write-up in `experiments/bm25-compare/` and a summary in the READMEs.

## 8. Changes after stage 1 (SciFact matched), 2026-11-30

Recorded here because each was decided **after** seeing SciFact test results.

1. **Lucene variant of ours** (`--variant lucene`, system `ours-lucene`).
   - Stage 1 showed six libraries with our tokens all at nDCG@10 0.6646 against our 0.6519, which points to the BM25 variant.
   - The option matches Lucene/`bm25s` exactly: `ln(1 + (N−n+.5)/(n+.5))` IDF and no `(k1+1)` factor. It is checked against bm25s scores in `crates/bm25/tests/rank_bm25_reference.rs` and against bm25s rankings in `score_check.csv`. Okapi stays the default.
   - **SciFact is not a fair test of this choice.** NFCorpus and FiQA (test splits unused so far) are the confirmation. Matching the Lucene libraries only closes the gap; beating them would need tokenization, tuning or title weighting.
2. **Orama adapter fixed; score marked unverified.**
   - Orama's own tokenizer returns each word once per text, and its index depends on it: every returned token adds 1 to the word's document count, and tf is stored as `count / tokens`.
   - The stage-1 adapter returned repeated tokens, which inflated document counts and broke the IDF. The adapter now returns unique tokens.
   - Even so, Orama ignores repeated words (tf = 1 / unique words) and prefix-matches, so it stays `approximate`. Its status is `unverified` until the investigation ends.
3. **Pass-to-pass spread** of p50 and p95 is now reported (`docs/formats.md` section 7).
4. **5-query time probe** before each timing run.
   - A system whose single timed pass is projected over 2 h is recorded as `timeout` without running.
   - A system projected over 30 min runs with 1 timed pass, 1 build and 1 memory run.
5. **Per-system git commit** in `status.csv`, since `--resume` can add systems to a run made on an earlier commit.
