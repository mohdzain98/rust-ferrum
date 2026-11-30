# bm25x 0.3.1, patched

Vendored from crates.io `bm25x` 0.3.1 (Apache-2.0, see LICENSE; upstream github.com/lightonai/bm25x)
for the single-thread library comparison in `docs/projects/01b-bm25-comparison.md`.

Changes:
- `Cargo.toml`: package renamed `bm25x-1thread`, library `bm25x_1thread`, so it can sit beside the
  unpatched crate in one binary.
- `Cargo.toml`: removed the `homepage` line (same as `repository`; silences a cargo warning).
- `src/index.rs` `capped_pool()`: thread count fixed at 1 instead of `min(cores, 12)`.

Nothing else is changed.
