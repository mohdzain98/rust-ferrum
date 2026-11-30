# compare/: BM25 library comparison adapters

This folder runs our BM25 and 14 other BM25 library configurations on the same data, so their scores and timings can be compared fairly. Plan: [docs/projects/01b-bm25-comparison.md](../docs/projects/01b-bm25-comparison.md). File formats and command line: [docs/formats.md](../docs/formats.md), section 7.

**The libraries are not reimplemented here.** Each language has one small **adapter** program. It reads the shared input files, calls the library's own build and search functions, times them with the shared protocol, and writes the shared run-file format. All BM25 logic stays inside the libraries.

## Layout

```
compare/
├── rust/
│   ├── src/main.rs              adapter (ours, bm25 crate, bm25x, bm25x-1thread)
│   ├── Cargo.toml               separate workspace; libraries pinned
│   └── vendor/bm25x-1thread/    COPY of bm25x 0.3.1 with a one-line patch
├── python/
│   └── adapter.py               adapter (rank_bm25, bm25s, bm25s-numba, bm25-rs)
├── go/
│   ├── main.go                  adapter (bm25-golang)
│   ├── go.mod                   points the library to third_party/
│   └── third_party/bm25-golang/ COPY of lenaxia/bm25-golang, unchanged
└── node/
    ├── adapter.mjs              adapter (fast-bm25, okapibm25, wink, minisearch, lunr, orama)
    ├── package.json             pinned versions
    └── node_modules/            from npm install (git-ignored)
```

## Where each library comes from

| Library | Source | Pinned in |
|---|---|---|
| ours (`ferrum-ir-bm25`) | this repo, `crates/bm25` | path dependency |
| `bm25` crate, `bm25x` (as shipped) | crates.io | `rust/Cargo.toml` |
| **`bm25x-1thread`** | **copied** into `rust/vendor/` | vendored 0.3.1 |
| `rank_bm25`, `bm25s`, numba | PyPI, main venv `python/.venv` | `python/requirements-compare.txt` |
| `bm25-rs` | PyPI **source distribution**, built locally in its own venv `python/.venv-bm25rs` | 1.0.4 |
| **`bm25-golang`** | **copied** into `go/third_party/` | commit `9cf7324` |
| fast-bm25, okapibm25, wink-bm25-text-search, minisearch, lunr, @orama/orama | npm | `node/package.json` (exact versions) |

### Why two libraries are copied
- **bm25x** builds its index with its own thread pool sized to the CPU count, ignoring `RAYON_NUM_THREADS`. The comparison requires single-thread runs, so the copy changes one line: `capped_pool()` uses `let n = 1;`.
  - The package is renamed `bm25x-1thread`, so the shipped and patched versions run as separate rows from one binary.
  - The Apache-2.0 licence is kept, and every change is listed in `vendor/bm25x-1thread/PATCHED.md`.
- **bm25-golang**'s `go.mod` declares the module path `lenaxia/bm25_golang`, which is not a downloadable address, so `go get` can't fetch it.
  - The copy is unchanged, without its test files, and pinned to commit `9cf7324`.
  - MIT licence kept; see `go/third_party/bm25-golang/VENDORED.md`.

The copies add about 5,600 lines of third-party code. They are kept byte-for-byte as published: pre-commit skips them, and `rust/` is its own Cargo workspace so `cargo fmt` and `clippy` don't treat the vendored crate as ours. `make loc` counts them, since it counts the whole codebase.

The whole `compare/` folder (adapters and copies) is marked `linguist-vendored` in the root `.gitattributes`, so GitHub's language bar shows only the ferrum implementation. `make loc` ignores `.gitattributes` and still counts it locally.

## What every adapter does

1. Load the inputs (not timed).
2. Build the index `--build-repeats` times (default 3), timing each build.
3. One untimed warm-up pass over all queries (JIT compilation for numba and Node happens here).
4. `--timed-passes` timed passes (default 5). Each query's latency is the median over passes.
5. Overhead probe: 200 calls with a word that is in no corpus.
6. Write the run file and `.meta.json`.

`--memory-run` (1 build + 1 pass) and `--load-only` (load and exit) exist for peak-memory measurement.

## How to run

Don't run adapters by hand for results. `python/compare.py` builds everything, sets single-thread environment variables, runs each system in turn, measures memory and scores all outputs with `python/evaluate.py`:

```sh
make compare                    # SciFact, matched mode
make compare DATASET=nfcorpus
make compare-check              # fmt, clippy, go vet, black, ruff for the adapters
```

Results go to `experiments/bm25-compare/<dataset>/<mode>/`; raw runs go to `data/compare/` (git-ignored).

### One-time setup
```sh
cd compare/node && npm install                     # npm libraries
cd compare/go && go build -o bin/compare-go .      # also done by compare.py
python/.venv/bin/pip install -r python/requirements-compare.txt
uv venv python/.venv-bm25rs --python 3.11
uv pip install --python python/.venv-bm25rs/bin/python --no-deps --no-binary bm25-rs "bm25-rs==1.0.4"
```
