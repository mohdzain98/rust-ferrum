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
              [--k 100] [--k1 1.5] [--b 0.75] [--epsilon 0.25]
              [--proximity <ALPHA> [--window 5] [--candidates 100]]
              [--system <NAME>]                # default: rust-bm25 or rust-bm25-proximity

bm25 query    --corpus <PATH> [--k 10] [--proximity <ALPHA> ...] <QUERY TEXT>
              # human-readable top-k to stdout: rank, score, doc_id, title

bm25 tokenize --input <PATH> --out <PATH>
              # input: corpus.jsonl or queries.*.jsonl; tokenizes title + " " + text when title exists
```

- `search` writes `<out>` and `<out stem>.meta.json`.
- `--proximity <ALPHA>` turns on the twist: the BM25 top `--candidates` are re-scored with `bm25 + ALPHA · bonus`, where the bonus sums `max(0, min(idf(a), idf(b))) / gap²` over pairs of distinct query words at most `--window` tokens apart. `--window` and `--candidates` require `--proximity`.
- Progress and errors go to stderr; `query` results go to stdout.
- Exit codes: `0` success, `1` runtime error (missing file, bad JSON), `2` bad arguments.
