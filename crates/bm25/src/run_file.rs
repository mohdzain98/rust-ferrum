//! JSON shapes shared with the Python harness. See `docs/formats.md`, sections 3 and 4.
//!
//! `#[derive(Serialize, Deserialize)]` lets serde turn these structs into JSON
//! and back. Field names become JSON keys.

use serde::{Deserialize, Serialize};

/// One line of a run file: the results for one query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunLine {
    pub query_id: String,
    /// Tokenize + score + top-k for this query, in microseconds.
    pub latency_us: f64,
    pub hits: Vec<RunHit>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunHit {
    pub doc_id: String,
    /// 1-based rank.
    pub rank: usize,
    pub score: f64,
}

/// Written next to a run file as `<name>.meta.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunMeta {
    pub system: String,
    pub tokenizer: String,
    pub params: MetaParams,
    pub corpus: String,
    pub queries: String,
    pub num_docs: usize,
    pub num_queries: usize,
    /// Tokenizing the corpus + building the index, in milliseconds. Excludes file reading.
    pub index_build_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaParams {
    pub k1: f64,
    pub b: f64,
    pub epsilon: f64,
    pub k: usize,
    /// BM25 formula: "okapi" or "lucene". Older run files lack it, so it defaults to "okapi".
    #[serde(default = "okapi")]
    pub variant: String,
    /// Present only for runs with the proximity bonus.
    /// `Option<T>` is Rust's "maybe a value": `Some(x)` or `None`, like
    /// `x | None` in Python type hints, but the compiler makes you handle `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proximity: Option<MetaProximity>,
}

fn okapi() -> String {
    "okapi".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MetaProximity {
    pub alpha: f64,
    pub window: u32,
    pub candidates: usize,
}

/// One line written by `bm25 tokenize`.
///
/// The `'a` is a *lifetime*: `id` borrows a string owned by someone else
/// (the loaded document), and the compiler checks that the document lives at
/// least as long as this struct. This avoids copying every ID just to print it.
#[derive(Debug, Serialize)]
pub struct TokenLine<'a> {
    pub id: &'a str,
    pub tokens: Vec<String>,
}
