//! Shared code for the comparison adapters: input loading and the Tantivy engine.
//!
//! The `compare-rust` binary (src/main.rs) times every Rust library; the
//! `tantivy-check` binary (src/bin/tantivy_check.rs) checks Tantivy's scores.
//! Both build Tantivy indexes with the same code from [`tantivy_engine`].

pub mod tantivy_engine;

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::Deserialize;

/// Boxed error for the adapter binaries, which only print errors.
pub type AppResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// One line of a token file (`docs/formats.md` section 7).
#[derive(Deserialize)]
struct TokenRow {
    id: String,
    tokens: Vec<String>,
}

/// Documents or queries in the two shapes libraries accept.
pub struct Texts {
    pub ids: Vec<String>,
    pub tokens: Vec<Vec<String>>,
    /// Tokens joined by single spaces, for libraries that take strings.
    pub joined: Vec<String>,
}

impl Texts {
    /// Reads a token file: `{"id", "tokens"}` per line.
    pub fn load(path: &Path) -> AppResult<Self> {
        let mut texts = Texts {
            ids: Vec::new(),
            tokens: Vec::new(),
            joined: Vec::new(),
        };
        for line in BufReader::new(File::open(path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: TokenRow = serde_json::from_str(&line)?;
            texts.joined.push(row.tokens.join(" "));
            texts.ids.push(row.id);
            texts.tokens.push(row.tokens);
        }
        Ok(texts)
    }
}
