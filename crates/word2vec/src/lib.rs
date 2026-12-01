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
//! - [`model`]: the two embedding matrices and one SGD step.
//! - [`train`]: epochs, learning-rate decay and loss logging.
//! - [`subword`]: the twist, character n-grams for unseen words (fastText).
//! - [`model_file`]: save and load a whole trained model (binary).
//! - [`embeddings`]: trained vectors: save/load, nearest neighbours, analogies.
//!
//! The `word2vec` command-line tool in `src/main.rs` uses this library.

pub mod embeddings;
pub mod model;
pub mod model_file;
pub mod negative;
pub mod pairs;
pub mod rng;
pub mod subword;
pub mod train;
pub mod vocab;

pub use embeddings::{Embeddings, LoadError, Neighbor};
pub use model::Model;
pub use model_file::SavedModel;
pub use negative::NegativeTable;
pub use rng::Rng;
pub use subword::{SubwordModel, SubwordParams};
pub use train::{EpochStats, SkipGram, TrainError, TrainParams, train, train_model};
pub use vocab::Vocab;
