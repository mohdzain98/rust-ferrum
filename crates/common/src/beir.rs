//! Loader for the BEIR-style files written by `python/prepare_data.py`.
//!
//! File formats are defined in `docs/formats.md`, section 2:
//! - `corpus.jsonl`: `{"id", "title", "text"}` per line
//! - `queries.<split>.jsonl`: `{"id", "text"}` per line
//! - `qrels.<split>.tsv`: `query_id  doc_id  relevance` with a header row

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::error::{Error, Result};

/// One corpus document.
///
/// `#[derive(Deserialize)]` asks serde to generate the JSON-parsing code at
/// compile time, a bit like a Pydantic model: field names must match the
/// JSON keys.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Document {
    pub id: String,
    /// Missing in query files, so it defaults to an empty string.
    #[serde(default)]
    pub title: String,
    pub text: String,
}

impl Document {
    /// The text that gets indexed: `title + " " + text`, same as Python.
    pub fn indexed_text(&self) -> String {
        format!("{} {}", self.title, self.text)
    }
}

/// One query.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Query {
    pub id: String,
    pub text: String,
}

/// Relevance judgements: `qrels[query_id][doc_id] = relevance`.
pub type Qrels = HashMap<String, HashMap<String, i32>>;

/// Reads every document from a `corpus.jsonl` file, in file order.
pub fn load_corpus(path: &Path) -> Result<Vec<Document>> {
    read_jsonl(path)
}

/// Reads every query from a `queries.<split>.jsonl` file, in file order.
pub fn load_queries(path: &Path) -> Result<Vec<Query>> {
    read_jsonl(path)
}

/// Reads any JSONL file into a `Vec<T>`.
///
/// This is a *generic* function: `T` is filled in by the caller
/// (`Document`, `Query`, ...). The bound `T: DeserializeOwned` says
/// "any type serde can build from JSON". Python duck-types this;
/// Rust checks it at compile time.
pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let reader = open(path)?;
    let mut rows = Vec::new();
    // `enumerate` gives (index, item) pairs, like Python's `enumerate`.
    for (index, line) in reader.lines().enumerate() {
        let line_no = index + 1;
        // `map_err` converts the std I/O error into our own `Error`, adding the path.
        let line = line.map_err(|source| io_error(path, source))?;
        if line.trim().is_empty() {
            continue;
        }
        let row = serde_json::from_str(&line).map_err(|source| Error::Json {
            path: path.to_path_buf(),
            line: line_no,
            source,
        })?;
        rows.push(row);
    }
    Ok(rows)
}

/// Reads a `qrels.<split>.tsv` file. The first line must be the header.
pub fn load_qrels(path: &Path) -> Result<Qrels> {
    let reader = open(path)?;
    let mut qrels = Qrels::new();
    for (index, line) in reader.lines().enumerate() {
        let line_no = index + 1;
        let line = line.map_err(|source| io_error(path, source))?;
        if line_no == 1 || line.trim().is_empty() {
            continue; // header row or trailing blank line
        }
        let tsv_error = |message: String| Error::Tsv {
            path: path.to_path_buf(),
            line: line_no,
            message,
        };
        let fields: Vec<&str> = line.split('\t').collect();
        // Slice patterns: this `let ... else` only succeeds when there are exactly 3 fields.
        let [query_id, doc_id, relevance] = fields[..] else {
            return Err(tsv_error(format!(
                "expected 3 tab-separated fields, found {}",
                fields.len()
            )));
        };
        let relevance: i32 = relevance
            .trim()
            .parse()
            .map_err(|_| tsv_error(format!("relevance is not an integer: {relevance:?}")))?;
        qrels
            .entry(query_id.to_owned()) // like dict.setdefault(query_id, {})
            .or_default()
            .insert(doc_id.to_owned(), relevance);
    }
    Ok(qrels)
}

fn open(path: &Path) -> Result<BufReader<File>> {
    let file = File::open(path).map_err(|source| io_error(path, source))?;
    Ok(BufReader::new(file))
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Writes `contents` to a unique temporary file and returns its path.
    fn temp_file(name: &str, contents: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ferrum-beir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join(name);
        std::fs::write(&path, contents).expect("write temp file");
        path
    }

    #[test]
    fn loads_corpus_and_queries() {
        let corpus = temp_file(
            "corpus.jsonl",
            "{\"id\":\"d1\",\"title\":\"T\",\"text\":\"body\"}\n\n{\"id\":\"d2\",\"title\":\"\",\"text\":\"x\"}\n",
        );
        let docs = load_corpus(&corpus).expect("load corpus");
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].indexed_text(), "T body");

        let queries = temp_file("queries.jsonl", "{\"id\":\"q1\",\"text\":\"hello\"}\n");
        let queries = load_queries(&queries).expect("load queries");
        assert_eq!(
            queries,
            [Query {
                id: "q1".into(),
                text: "hello".into()
            }]
        );
    }

    #[test]
    fn query_file_parses_as_document_with_empty_title() {
        let path = temp_file("q-as-doc.jsonl", "{\"id\":\"q1\",\"text\":\"hello\"}\n");
        let rows: Vec<Document> = read_jsonl(&path).expect("parse");
        assert_eq!(rows[0].title, "");
    }

    #[test]
    fn bad_json_reports_line_number() {
        let path = temp_file("bad.jsonl", "{\"id\":\"d1\",\"text\":\"ok\"}\n{not json}\n");
        let err = load_corpus(&path).expect_err("should fail");
        assert!(matches!(err, Error::Json { line: 2, .. }), "got {err}");
    }

    #[test]
    fn loads_qrels_and_rejects_bad_rows() {
        let path = temp_file(
            "qrels.tsv",
            "query_id\tdoc_id\trelevance\nq1\td1\t1\nq1\td2\t2\n",
        );
        let qrels = load_qrels(&path).expect("load qrels");
        assert_eq!(qrels["q1"]["d2"], 2);

        let bad = temp_file("bad.tsv", "query_id\tdoc_id\trelevance\nq1\td1\n");
        assert!(matches!(load_qrels(&bad), Err(Error::Tsv { line: 2, .. })));
    }

    #[test]
    fn missing_file_is_io_error() {
        let err = load_corpus(Path::new("/definitely/missing.jsonl")).expect_err("should fail");
        assert!(matches!(err, Error::Io { .. }));
    }
}
