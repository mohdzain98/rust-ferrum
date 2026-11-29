# Python harness

Python prepares data, runs reference baselines, scores results and launches benchmarks. The algorithms themselves are in Rust. The two sides exchange the files defined in [docs/formats.md](../docs/formats.md).

## Setup

From the repo root, with Python 3.11 or newer:

```sh
make setup
```

This creates `python/.venv`, installs `requirements-dev.txt` (the harness plus pre-commit, black and ruff) and installs the git hooks. VS Code picks up the venv from `.vscode/settings.json` and activates it in new terminals.

Manual equivalent: `python3 -m venv python/.venv && python/.venv/bin/pip install -r python/requirements-dev.txt`.

The commands below run from `python/`; `make run`, `make data` and `make test-py` wrap them.

## One command

```sh
.venv/bin/python run.py                       # BM25 on the SciFact test split
.venv/bin/python run.py --split train --name bm25-baseline-train
```

`run.py` does all of this:
1. downloads SciFact into `data/scifact/` if it is missing;
2. builds the Rust CLI in release mode;
3. checks the Rust and Python tokenizers agree on every document and query;
4. runs Rust BM25 and `rank_bm25`;
5. compares their scores (`score_check.json`);
6. scores both with the same code, cross-checked against `pytrec_eval`;
7. writes `results.csv`, `per_query.csv` and `env.json` to `experiments/<name>/`.

Run files go to `data/runs/<timestamp>/`, which git ignores.

## Scripts

| Script | Does |
|--------|------|
| `prepare_data.py` | Download BEIR SciFact and write `data/scifact/` |
| `baseline.py` | Run `rank_bm25` and write a run file in the shared format |
| `evaluate.py score` | recall@10, nDCG@10 and latency for any run files |
| `evaluate.py compare` | Score and ranking agreement between two runs |
| `evaluate.py parity` | Rust vs Python tokenizer check |
| `run.py` | All of the above in one go |

## Tests

```sh
.venv/bin/python -m unittest discover tests
```
