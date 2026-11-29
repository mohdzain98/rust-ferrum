# Common commands for rust-ferrum. Run `make` or `make help` to list them.

PYTHON  ?= python3
VENV    := python/.venv
PY      := $(VENV)/bin/python
CORPUS  := data/scifact/corpus.jsonl

# Overridable: make run NAME=bm25-proximity/train SPLIT=train ALPHAS="0.1 0.5 1"
NAME    ?= bm25-baseline
SPLIT   ?= test
ALPHAS  ?=
WINDOW  ?= 5
Q       ?= vitamin D and bone density

.DEFAULT_GOAL := help
.PHONY: help setup hooks fmt fmt-check lint test test-rust test-py check pre-commit data run bench query build clean

help: ## List commands
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-11s %s\n", $$1, $$2}'

# ---- setup ---------------------------------------------------------------

$(PY):
	$(PYTHON) -m venv $(VENV)

setup: $(PY) ## Create python/.venv, install requirements, install git hooks
	$(PY) -m pip install -q -r python/requirements-dev.txt
	$(MAKE) hooks

hooks: ## Install pre-commit (commit) and test (push) git hooks
	$(VENV)/bin/pre-commit install

# ---- quality -------------------------------------------------------------

fmt: ## Format Rust and Python
	cargo fmt --all
	$(VENV)/bin/black python
	$(VENV)/bin/ruff check --fix python

fmt-check: ## Check formatting without changing files
	cargo fmt --all --check
	$(VENV)/bin/black --check python

lint: ## clippy (warnings are errors) and ruff
	cargo clippy --all-targets -- -D warnings
	$(VENV)/bin/ruff check python

test-rust: ## Rust tests
	cargo test

test-py: ## Python harness tests
	cd python && .venv/bin/python -m unittest discover -q tests

test: test-rust test-py ## All tests

check: fmt-check lint test ## Everything required before calling work done

pre-commit: ## Run every pre-commit hook on all files
	$(VENV)/bin/pre-commit run --all-files

# ---- data and experiments -----------------------------------------------

data: ## Download SciFact into data/scifact/
	cd python && .venv/bin/python prepare_data.py

run: ## Build, run Rust + rank_bm25 (+ proximity), write experiments/$(NAME)/ (NAME= SPLIT= ALPHAS= WINDOW=)
	cd python && .venv/bin/python run.py --name $(NAME) --split $(SPLIT) --window $(WINDOW) $(if $(ALPHAS),--alphas $(ALPHAS))

bench: ## Criterion benchmarks on SciFact (release; needs `make data`)
	cargo bench -p ferrum-ir-bm25

query: ## One BM25 query on SciFact: make query Q="your words"
	cargo run --release -q -p ferrum-ir-bm25 -- query --corpus $(CORPUS) $(Q)

build: ## Release build of all crates
	cargo build --release

clean: ## Remove Rust build output (keeps data/ and the venv)
	cargo clean
