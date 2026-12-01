# File formats and CLI contract

Rust and Python talk only through the files below. Change this page first, then both sides, in the same commit.

All text files are UTF-8, `\n` line endings. JSONL = one JSON object per line, no trailing commas, no blank lines.

## 1. Tokenizer `simple-v1`

Both sides implement exactly this:

1. Lowercase the whole string (Python `str.lower()`, Rust `str::to_lowercase()`).
2. A token is a maximal run of characters where the character is alphanumeric
   (Python `ch.isalnum()`, Rust `char::is_alphanumeric()`). Every other character separates tokens.
3. No stemming, no stopwords, no length filter. Empty input gives an empty list.

Example: `"BRCA1-mutations in 5′ UTR (n=12)"` → `["brca1", "mutations", "in", "5", "utr", "n", "12"]`

Python and Rust disagree on a few rare Unicode characters (for example combining marks). So a **parity check** runs over every SciFact document and query before any scores are compared (see `bm25 tokenize` below). If it finds mismatches, we either fix the rule or fall back to an ASCII-only rule (`simple-ascii-v1`), and record the result here.

## 2. Dataset files (written by `python/prepare_data.py`)

```
data/scifact/
├── corpus.jsonl          # every document
├── queries.train.jsonl   # only queries that have train qrels
├── queries.test.jsonl    # only queries that have test qrels
├── qrels.train.tsv
├── qrels.test.tsv
└── manifest.json
```

**`corpus.jsonl`**, one document per line, in BEIR's original order. That order defines the document index used for tie-breaks.
```json
{"id": "4983", "title": "Microstructural development of human newborn ...", "text": "Alterations of the architecture of ..."}
```
The text that gets indexed is `title + " " + text`, the same on both sides.

**`queries.<split>.jsonl`**
```json
{"id": "1", "text": "0-dimensional biomaterials show inductive properties."}
```

**`qrels.<split>.tsv`**, tab-separated, with a header row
```
query_id	doc_id	relevance
1	31715818	1
```

**`manifest.json`**: source URL, SHA-256 of the downloaded zip, row counts per file, download time (UTC, ISO 8601).

## 3. Run file (written by Rust **and** by `python/baseline.py`)

`data/runs/<run_id>/<system>.jsonl`, one line per query, in the same order as the queries file:

```json
{"query_id": "1", "latency_us": 41.7, "hits": [{"doc_id": "31715818", "rank": 1, "score": 14.203125}, {"doc_id": "13734012", "rank": 2, "score": 11.875}]}
```

- `hits` holds up to `k` documents with score > 0, sorted by score descending. Ties go to the lower document index (corpus order).
- `rank` starts at 1.
- `score` is an `f64`, written with full round-trip precision.
- `latency_us` is a float, wall-clock time for one query: tokenize, score, select top-k. It excludes file I/O and index build. Both sides measure it the same way.

**`<system>.meta.json`**, next to the run file:
```json
{
  "system": "rust-bm25",
  "tokenizer": "simple-v1",
  "params": {"k1": 1.5, "b": 0.75, "epsilon": 0.25, "k": 100},
  "corpus": "data/scifact/corpus.jsonl",
  "queries": "data/scifact/queries.test.jsonl",
  "num_docs": 5183,
  "num_queries": 300,
  "index_build_ms": 134.1
}
```
Runs with the proximity twist add `"proximity": {"alpha": 0.5, "window": 5, "candidates": 100}` inside `params`; plain runs have no `proximity` key.

`system` names: `rust-bm25`, `py-rank-bm25`, and `rust-bm25-proximity` (CLI default) or `rust-bm25-prox-a<ALPHA>` (set by `run.py`, e.g. `rust-bm25-prox-a0.5`). `index_build_ms` covers tokenizing the corpus and building the index, not reading the file. Hardware and git commit are recorded once per run by `run.py` in `env.json`, not by each system.

## 4. Token dump (parity check)

`bm25 tokenize` writes one line per input row:
```json
{"id": "4983", "tokens": ["microstructural", "development", "..."]}
```
`python/evaluate.py parity` tokenizes the same rows in Python and reports every mismatch.

## 5. Results (written by `python/evaluate.py`, collected by `python/run.py`)

`run.py` also writes `score_check.json` (output of `evaluate.py compare` between the Rust and Python runs).

`experiments/<crate>-<tweak>/results.csv`, one row per system:
```
system,split,num_queries,recall@10,ndcg@10,latency_p50_us,latency_p95_us,index_build_ms,run_id
```

`experiments/<crate>-<tweak>/per_query.csv`, for paired significance tests:
```
system,query_id,recall@10,ndcg@10
```

`experiments/<crate>-<tweak>/significance.csv`, each system against `rust-bm25`, when there is more than one Rust system:
```
system,baseline,metric,mean_diff,wins,losses,ties,p_value
```
`p_value` is two-sided, from a paired randomization (sign-flip) test with 10,000 permutations and seed 0.

`experiments/<crate>-<tweak>/env.json`: CPU, RAM, OS, `rustc --version`, Python version, package versions, git commit.

Metric definitions:
- Only queries in the qrels file count. A query with no hits scores 0.
- `recall@10` = relevant docs in the top 10 / all relevant docs for that query.
- `ndcg@10`: gain = qrels `relevance`, discount = `1 / log2(rank + 1)`, ideal order = qrels sorted by relevance. This is the BEIR / `pytrec_eval` definition. `evaluate.py` cross-checks itself against `pytrec_eval` once.

## 6. `bm25` CLI

```
bm25 search   --corpus <PATH> --queries <PATH> --out <PATH>
              [--k 100] [--k1 1.5] [--b 0.75] [--epsilon 0.25] [--variant okapi|lucene]
              [--proximity <ALPHA> [--window 5] [--candidates 100]]
              [--system <NAME>]                # default: rust-bm25 or rust-bm25-proximity

bm25 query    --corpus <PATH> [--k 10] [--proximity <ALPHA> ...] <QUERY TEXT>
              # human-readable top-k to stdout: rank, score, doc_id, title

bm25 tokenize --input <PATH> --out <PATH>
              # input: corpus.jsonl or queries.*.jsonl; tokenizes title + " " + text when title exists
```

- `search` writes `<out>` and `<out stem>.meta.json`.
- `--variant okapi|lucene` (default `okapi`; on `search` and `query`) picks the BM25 formula. `lucene` matches Lucene and `bm25s`: `ln(1 + …)` IDF and no `(k1 + 1)` factor. `search` records it as `params.variant` in the meta file; older meta files without it are Okapi.
- `--proximity <ALPHA>` turns on the twist: the BM25 top `--candidates` are re-scored with `bm25 + ALPHA · bonus`, where the bonus sums `max(0, min(idf(a), idf(b))) / gap²` over pairs of distinct query words at most `--window` tokens apart. `--window` and `--candidates` require `--proximity`.
- Progress and errors go to stderr; `query` results go to stdout.
- Exit codes: `0` success, `1` runtime error (missing file, bad JSON), `2` bad arguments.

## 7. Library comparison (`docs/projects/01b-bm25-comparison.md`)

### Inputs
- Raw text: the dataset files of section 2, in `data/<dataset>/` (`scifact`, `nfcorpus`, `fiqa`, `arguana`).
- Matched mode: `data/compare/<dataset>/tokens.corpus.jsonl` and `tokens.queries.<split>.jsonl`. These are `bm25 tokenize` output (section 4): `{"id", "tokens"}`, the `simple-v1` tokens.

### Adapter command line (the same flags in every runtime)
```
<adapter> --library <NAME> --mode matched|defaults
          --corpus <PATH> --queries <PATH> --out <RUN.jsonl>
          [--k 100] [--k1 <X> --b <Y>]          # omitted in defaults mode
          [--timed-passes 5] [--build-repeats 3]
          [--memory-run]                        # 1 build + 1 pass, for peak RSS
          [--load-only]                         # import + load files, then exit
```
- `matched`: `--corpus`/`--queries` are token files. Libraries that need strings get tokens joined by single spaces, with a whitespace tokenizer.
- `defaults`: `--corpus`/`--queries` are raw dataset files. Text = `title + " " + text`.
- Order in a normal run: index build `--build-repeats` times (keep the last), one untimed warm-up pass, `--timed-passes` timed passes, then the overhead probe.
- Exit codes: 0 success, 1 runtime error, 2 bad arguments, 3 library refused the input (e.g. empty document). The message goes to stderr and is kept in the status table.

### Run file
As section 3, with these extra fields per line:
```json
{"query_id": "1", "latency_us": 41.7, "latency_runs_us": [42.0, 41.7, 41.1, 43.0, 41.5], "hits": [{"doc_id": "31715818", "rank": 1, "score": 14.2}]}
```
- `latency_us` is the median of `latency_runs_us`.
- `hits` are in the library's own order, with its own scores; the evaluator applies the ranking rules (plan §5).

### Meta file (`<run>.meta.json`)
```json
{
  "system": "bm25s-numba", "library": "bm25s", "library_version": "0.3.17",
  "runtime": "python 3.11.5 + numba 0.x", "mode": "matched",
  "params": {"k1": 1.5, "b": 0.75, "k": 100, "method": "lucene"},
  "tokenizer": "simple-v1",
  "num_docs": 5183, "num_queries": 300,
  "index_build_ms": 61.2, "index_build_runs_ms": [63.0, 61.2, 60.9],
  "timed_passes": 5, "pass_total_ms": [12.1, 12.0, 12.3, 12.0, 12.2],
  "overhead_us": 3.1,
  "notes": ["JIT compiled during warm-up"]
}
```
`overhead_us` is the median time of 200 calls with a one-word query whose word is not in the index (`zzqqxxnotaword`).

### Results (`experiments/bm25-compare/<dataset>/<mode>/`)
- `results.csv`, one row per system:
  ```
  system,library,runtime,mode,dataset,split,status,num_queries,ndcg@10,recall@10,p50_ms,p95_ms,p50_pass_min_ms,p50_pass_max_ms,p95_pass_min_ms,p95_pass_max_ms,index_ms,peak_mem_mb,peak_mem_min_mb,peak_mem_max_mb,overhead_us,dropped_identical,dropped_nonpositive,notes
  ```
  - `status` is `ok`, `approximate`, `unverified` (adapter under investigation), `not-matchable`, `not-tunable`, `failed` or `timeout`. Cells of runs that did not happen stay empty.
  - `p50_ms`/`p95_ms` use each query's median over passes. The `*_pass_min/max_ms` columns are the lowest and highest p50 and p95 computed separately for each timed pass, i.e. the pass-to-pass spread.
- `per_query.csv`: `system,query_id,ndcg@10,recall@10`.
- `significance.csv`: `system,baseline,metric,mean_diff,wins,losses,ties,p_value,p_holm`. The baseline is `ours`, with Holm–Bonferroni correction across systems per metric.
- `score_check.csv`: agreement per system with each reference, `rank-bm25` (Okapi) and `bm25s` (Lucene): `system,reference,score_divided_by,max_abs_score_diff,identical_top10_fraction`. Tantivy's scores are divided by 2.2 = 1 + k1 before comparing.
- `tantivy_check.csv` (only when Tantivy runs): one row per query, written by `compare/rust` `tantivy-check`: `query_id,tantivy_top10,quantized_top10,exact_top10,max_abs_tantivy_vs_quantized,top100_identical_to_exhaustive,top100_same_set_as_exhaustive,max_cutoff_gap`. `max_cutoff_gap` is, when the top-100 sets differ, the largest distance between the score of a document in only one of the two lists and the cutoff score (the lower of the exhaustive 100th and 101st scores); 0 means the sets differ only by exact ties at the cutoff. `quantized`/`exact` are exhaustive recomputations of Tantivy's formula with fieldnorm-quantized and with true document lengths; top-10 lists are space-separated doc IDs in trec_eval order.
- `tantivy_check_summary.json`: totals of the above, plus how many queries' top 10 differs from bm25s and how many of those differences are explained by quantization (Tantivy's top 10 equals the quantized recomputation exactly; near-ties ordered differently by f32 rounding count as unexplained), and `max_cutoff_gap_where_sets_differ`.
- Folders: `<mode>/` at k1 = 1.5, b = 0.75; `<mode>-k<k1>-b<b>/` otherwise (e.g. `matched-k1.2-b0.75/`).
- `status.csv`: `system,match,status,seconds,projected_seconds,git_commit,git_dirty,error`. `projected_seconds` comes from a 5-query probe run before each timing run; a system whose single timed pass is projected over 2 h is recorded as `timeout` without running.
- `env.json`: as section 5, plus every runtime's version.

## 8. Word2vec data and vectors (`docs/projects/02-word2vec.md`)

Written by `python/prepare_word2vec.py` into `data/word2vec/` (git-ignored):

| File | Content |
|---|---|
| `text8.txt` | the text8 corpus as distributed: one line of lowercase a–z words separated by single spaces. `simple-v1` is the identity on it; `prepare_word2vec.py` checks this |
| `text8.heldout.txt` | the same corpus with every held-out word removed (the words before and after it become neighbours) |
| `heldout.txt` | the held-out words, one per line, sorted |
| `eval/wordsim353.tsv`, `eval/simlex999.tsv`, `eval/rw.tsv` | header `word1\tword2\tscore`, then one pair per line. Each word is passed through `simple-v1`; a pair is dropped if either word does not give exactly one token |
| `eval/analogies.txt` | Google analogies in gensim's `questions-words.txt` format (`: section` lines, then `a b c d`), lowercased |
| `manifest.json` | source URL (or gensim version for bundled files), SHA-256, counts, dropped pairs, held-out seed and fraction |

**Held-out words:** the words of WordSim-353 and SimLex-999 that occur at least 5 times in text8; 10% of them are drawn with Python `random.Random(seed=13)` from the sorted list.

**Vector file** (written by Rust and by the gensim baseline): word2vec **text format**. The first line is `<vocab size> <dim>`; then one line per word, `word v1 … vdim`, separated by single spaces. Values are printed with enough digits to round-trip `f32`. Words appear in vocabulary order (count descending). gensim reads it with `KeyedVectors.load_word2vec_format(path, binary=False)`.

**Training metadata** (`<vectors>.meta.json`, written by `word2vec train --out`):

- `system`, `version`, `corpus`, `min_count`, `threads` (1), `vocab_size`, `raw_words`;
- `params`: `dim`, `window`, `negative`, `ns_exponent`, `sample`, `alpha`, `min_alpha`, `epochs`, `seed`, `eval_pairs`;
- `subwords`: `{min_n, max_n, buckets}` for `--subwords` runs, else null; `extra_words`: how many words were saved after the vocabulary with vectors built from n-grams only (`--extra-words`). Those rows come after the vocabulary rows, so the first `vocab_size` rows are always trained words;
- `read_seconds` (reading the corpus), `vocab_seconds` (counting, vocabulary, encoding) and `train_seconds` (all epochs, including evaluation-sample scoring);
- `epochs`: one object per epoch with `epoch`, `trained_words`, `pairs`, `mean_loss` (online), `eval_loss` (frozen sample, or null), `wrong_skip_rate`, `wrong_skip_loss`, `lr` and `seconds`.

**Model file** (`word2vec train --save-model <path>`): everything needed to keep using a trained model, including vectors for new unseen words from a subword model. Binary, little-endian, written and read only by Rust:

| Field | Type |
|---|---|
| magic | 4 bytes `FW2V` |
| format version | u32, `1` |
| kind | u8: `0` plain word2vec, `1` subword |
| dim, vocab size | u32, u32 |
| min_n, max_n, buckets | u32 × 3, subword only |
| vocabulary, in id order | per word: byte length u32, UTF-8 bytes, count u64 |
| input matrix | f32 × (vocab + buckets) × dim, row-major (buckets = 0 for plain) |
| output matrix | f32 × vocab × dim |

A subword model with 2M buckets and dim 100 is about 830 MB. `word2vec vectors --model <path> [--words <file>] --out <vectors.txt>` writes word2vec text format: the vocabulary, then each listed word not in it (n-gram vector; skipped for plain models).
