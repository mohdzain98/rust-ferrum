//! Error type for loading data files.
//!
//! Rust has no exceptions. A function that can fail returns `Result<T, E>`:
//! either `Ok(value)` or `Err(error)`. The caller must handle both, usually
//! with the `?` operator, which returns the error early (like letting a Python
//! exception propagate, but visible in the function signature).

use std::fmt;
use std::path::PathBuf;

/// Shorthand: `Result<T>` means `std::result::Result<T, ferrum_ir_common::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while reading dataset files.
///
/// An `enum` in Rust can carry data in each variant, so every error keeps the
/// file path and line number that caused it.
#[derive(Debug)]
pub enum Error {
    /// Opening, reading or writing a file failed.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A JSONL line was not valid JSON or had the wrong fields.
    Json {
        path: PathBuf,
        line: usize,
        source: serde_json::Error,
    },
    /// A TSV line had the wrong shape.
    Tsv {
        path: PathBuf,
        line: usize,
        message: String,
    },
}

// `Display` is what `println!("{err}")` uses: the human-readable message.
// It plays the role of Python's `__str__`.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Json { path, line, source } => {
                write!(f, "{}:{line}: invalid JSON: {source}", path.display())
            }
            Error::Tsv {
                path,
                line,
                message,
            } => write!(f, "{}:{line}: {message}", path.display()),
        }
    }
}

// Implementing the standard `Error` trait lets this type work with `?` in code
// that returns `Box<dyn std::error::Error>`, and exposes the underlying cause.
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Json { source, .. } => Some(source),
            Error::Tsv { .. } => None,
        }
    }
}
