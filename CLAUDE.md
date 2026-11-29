# rust-ferrum

Retrieval algorithms from scratch in Rust. Learning repo, one crate per project.
Owner background: Python data science / GenAI engineer, new to Rust.

## Your role (Claude Code)
- Claude writes all the code, including the core algorithms. The owner learns by reading it.
- Write code to be read by someone new to Rust: module docs that explain the idea, comments on non-obvious Rust (ownership, borrowing, traits, iterators), and Python comparisons where they help.
- After each piece of work, explain the main Rust concepts it used and point to the lines that show them.
- When the owner asks a question or tries a change: give a hint first, then a small example, then the solution if asked.
- Explain compiler errors in plain words and relate them to Python where it helps.
- Challenge each "twist": name weaknesses, prior work and an experiment that could disprove it.
- Never invent results. Report only numbers from commands that were actually run.

## Layout
    rust-ferrum/
    ├── Cargo.toml        # [workspace] members = ["crates/*"]
    ├── CLAUDE.md
    ├── README.md         # overview, headline results
    ├── ROADMAP.md        # project status table
    ├── docs/
    │   ├── formats.md    # file formats and CLI contracts between Rust and Python
    │   └── projects/     # one implementation plan per project
    ├── python/           # harness only: data prep, baselines, metrics, runs, plots
    ├── crates/
    │   ├── common/       # tokenizer, dataset loading
    │   ├── bm25/         # src/, tests/, benches/
    │   ├── word2vec/
    │   ├── hybrid/       # depends on bm25 and word2vec
    │   ├── toc/
    │   ├── rerank/
    │   └── hnsw/
    ├── experiments/      # one folder per tweak, e.g. bm25-proximity/
    │   └── <crate>-<tweak>/   # notes.md, results.csv
    └── data/             # git-ignored

- Create a crate only when its project starts. Every folder under `crates/` needs a `Cargo.toml`.
- Package names use the `ferrum-ir-` prefix so they group on crates.io (`ferrum-ir-bm25`, `ferrum-ir-common`, `ferrum-ir-hnsw`, ...); the bare `ferrum-` prefix is crowded by unrelated projects. Folders stay short (`crates/bm25`). In code the library is `ferrum_ir_bm25`. Binaries keep short names (`bm25`) via `[[bin]]`. Cargo commands use the package name: `cargo test -p ferrum-ir-bm25`.
- Benchmarks live in each crate's `benches/`, with the simple baseline beside them. A root `benches/` is not picked up in a virtual workspace.
- Keep failed experiments and note why they failed.
- `rerank` receives section titles as input data and does not depend on `toc`.
- Mark a project ✅ in `ROADMAP.md` only when its "Done" criteria are met.

## Rust core, Python harness
- Core algorithms, indexes and scoring stay in Rust.
- Python (in `python/`) only prepares data, runs reference baselines, computes comparison metrics, launches benchmarks and plots results.
- Rust and Python exchange JSONL/CSV files defined in `docs/formats.md`. No PyO3 yet.
- Change a format in `docs/formats.md` first, then both sides, in the same commit.
- The tokenizer is defined once in `docs/formats.md` and implemented on both sides; a parity check must pass before scores are compared.
- Rust and Python outputs are scored by the same Python code (`python/evaluate.py`).
- Python may use any libraries for the harness; reference baselines come from established libraries (e.g. `rank_bm25`), never reimplemented.
- Claude may write the Python harness. Results tables in `experiments/` come only from `python/run.py` output.

## Rules
- Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` before calling work done.
- Return `Result` for recoverable errors; avoid `unwrap()` outside tests.
- No `unsafe`. Ask before adding a crate, and say why it is needed.
- The algorithm being learned must not come from a crate.
- Benchmark in release mode only. Fix random seeds. Record hardware and dataset.
- Keep datasets and model files out of git.

## Order
bm25 → word2vec → hybrid → toc → rerank → hnsw (the reranker uses section titles produced by toc).

## Projects

### 1. `bm25`: BM25 with inverted index
- What: keyword ranking from term frequency, term rarity and document length.
- Build: tokenizer, inverted index, scoring, top-k, small CLI.
- Check: scores against Python `rank_bm25`, matching its tokenizer, IDF variant and parameters.
- Twist: word-proximity bonus.
- Learn: structs, HashMap, ownership.
- Done: tests pass; recall@10, nDCG@10 and latency for baseline and twist on BEIR SciFact.

### 2. `word2vec`: Word2Vec
- What: word vectors learned from nearby words.
- Build: vocabulary, training pairs, skip-gram with negative sampling, save/load, nearest neighbours.
- Check: loss falls; compare similarity results with gensim on the same larger text corpus.
- Twist: character n-grams for unseen words (the fastText idea).
- Learn: slices, math loops, randomness.
- Done: word-similarity score and training time reported, including unseen-word tests.

### 3. `hybrid`: Hybrid search
- What: keyword plus vector retrieval.
- Build: use `bm25` and `word2vec`, optionally a pretrained embedding model for comparison; weighted score fusion and reciprocal rank fusion.
- Check: each retriever alone against the fused result.
- Twist: weights that change by query type.
- Learn: traits, modules.
- Done: comparison table on SciFact; weights tuned on training queries, reported on test queries.

### 4. `toc`: TOC builder
- What: table of contents as a tree.
- Build: Markdown headings (skip code blocks) into a nested tree; later PDF using font size and position through an existing parser such as `pdfium-render`.
- Check: against 20-30 hand-labelled documents.
- Twist: find sections without headings from topic shifts.
- Learn: enums, trees, recursion.
- Done: heading precision/recall and level accuracy.

### 5. `rerank`: Reranker
- What: reorders the top 50 candidates.
- Build: signals (retrieval score, proximity, section title match, near-duplicate penalty) and a combined score.
- Check: with and without each signal.
- Twist: the signal combination itself.
- Learn: iterators, sorting.
- Done: nDCG@10 and added latency. SciFact may lack sections; test the title signal on structured documents.

### 6. `hnsw`: HNSW vector index
- What: approximate nearest-neighbour search on a layered graph.
- Build: exact search first, then HNSW insert and search.
- Check: recall@10 against exact search.
- Twist: filtered search by document.
- Learn: graphs, rayon.
- Done: recall-versus-latency results for several ef values, with and without filters.

## Per-crate README
Goal, how to run, results table, what failed, what was learned.
