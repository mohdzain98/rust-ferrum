//! Word2vec (skip-gram with negative sampling), written from scratch.
//!
//! Words that appear near the same words get similar vectors. The plan, the
//! formulas and the details copied from word2vec.c / gensim are in
//! `docs/projects/02-word2vec.md`.
//!
//! - [`vocab`]: word ids, counts and subsampling probabilities.
//! - [`rng`]: our own seedable random number generator (SplitMix64).
//! - [`negative`]: drawing negative words with probability ∝ count^0.75.
//! - [`pairs`]: subsampling, the dynamic window and (center, context) pairs.
//!
//! The `word2vec` command-line tool in `src/main.rs` uses this library.

pub mod negative;
pub mod pairs;
pub mod rng;
pub mod vocab;

pub use negative::NegativeTable;
pub use rng::Rng;
pub use vocab::Vocab;
