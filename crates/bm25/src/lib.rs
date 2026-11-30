//! BM25 ranking with an inverted index, written from scratch.
//!
//! - [`index`]: builds the inverted index and scores queries (the algorithm).
//! - [`topk`]: picks the best `k` documents from a score array.
//! - [`proximity`]: the twist, a bonus when query words occur close together.
//! - [`run_file`]: the JSON shapes written for Python to evaluate (`docs/formats.md`).
//!
//! The `bm25` command-line tool in `src/main.rs` uses this library.
//! Implementation plan: `docs/projects/01-bm25.md`.

pub mod index;
pub mod proximity;
pub mod run_file;
pub mod topk;

pub use index::{Bm25Error, Bm25Index, Bm25Params, Posting, Variant};
pub use proximity::ProximityParams;
pub use topk::{Hit, sort_hits, top_k};
