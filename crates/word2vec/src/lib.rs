//! Word2vec (skip-gram with negative sampling), written from scratch.
//!
//! Words that appear near the same words get similar vectors. The plan, the
//! formulas and the details copied from word2vec.c / gensim are in
//! `docs/projects/02-word2vec.md`.
//!
//! - [`vocab`]: word ids, counts and subsampling probabilities.
//!
//! The `word2vec` command-line tool in `src/main.rs` uses this library.

pub mod vocab;

pub use vocab::Vocab;
