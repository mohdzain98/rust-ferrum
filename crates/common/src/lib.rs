//! Shared building blocks for the rust-ferrum crates.
//!
//! - [`tokenizer`]: the `simple-v1` tokenizer, shared with Python (see `docs/formats.md`).
//! - [`beir`]: loads the dataset files written by `python/prepare_data.py`.
//! - [`error`]: the error type returned by fallible functions here.
//!
//! In Python a package exposes modules through `__init__.py`. In Rust, `lib.rs`
//! is the crate root and each `pub mod name;` line pulls in `src/name.rs`.

pub mod beir;
pub mod error;
pub mod tokenizer;

// Re-export so callers can write `ferrum_ir_common::Error` instead of `ferrum_ir_common::error::Error`.
pub use error::{Error, Result};
