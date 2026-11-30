//! The inverted index and BM25 Okapi scoring.
//!
//! # The idea
//!
//! A forward index maps document → words. An *inverted* index maps
//! word → the documents that contain it (its *postings list*). To score a
//! query we only walk the postings of the query words, instead of reading
//! every document.
//!
//! ```text
//! "cat" → [(doc 0, tf 1), (doc 2, tf 1)]
//! "dog" → [(doc 1, tf 1), (doc 2, tf 1)]
//! ```
//!
//! # The formula (as in Python `rank_bm25.BM25Okapi`)
//!
//! ```text
//! score(q, d) = Σ over query tokens t:
//!     idf(t) · tf·(k1 + 1) / (tf + k1·(1 − b + b·|d|/avgdl))
//! idf(t) = ln(N − df + 0.5) − ln(df + 0.5)
//! ```
//!
//! Three details are copied from `rank_bm25` so scores match bit for bit:
//! 1. An IDF below zero (word in more than half the documents) is replaced
//!    by `epsilon × average IDF`. The average includes the negative values
//!    and is summed in the order words were first seen in the corpus.
//! 2. A query token that appears twice is counted twice.
//! 3. The arithmetic is done in the same order as the Python code.
//!
//! # Positions
//!
//! The index also keeps where each word occurs in each document, for the
//! proximity bonus in [`crate::proximity`]. They are stored *flat*, the same
//! layout as `scipy.sparse.csr_matrix`: one long `positions` vector per word,
//! plus `offsets` saying where each posting's slice starts and ends.
//!
//! ```text
//! "a" in "a b a" (doc 0) and "a" (doc 2):
//!   postings  = [(doc 0, tf 2), (doc 2, tf 1)]
//!   positions = [0, 2, 0]
//!   offsets   = [0, 2, 3]   → doc 0 uses positions[0..2], doc 2 uses positions[2..3]
//! ```
//!
//! One big vector per word is much cheaper than a small `Vec` per posting:
//! fewer allocations, and the numbers sit next to each other in memory.
//!
//! # Variants
//!
//! [`Variant::Okapi`] (the default) is the formula above. [`Variant::Lucene`] is
//! the one used by Lucene, Elasticsearch and `bm25s` (`method="lucene"`):
//!
//! ```text
//! idf(t)  = ln(1 + (N − df + 0.5) / (df + 0.5))       never negative, no epsilon
//! term    = idf(t) · tf / (tf + k1·(1 − b + b·|d|/avgdl))   no (k1 + 1) factor
//! ```
//!
//! Dropping `(k1 + 1)` multiplies every score by the same constant, so it does
//! not change rankings; it is kept out so scores match `bm25s` directly.
//! The Lucene variant was added after seeing SciFact test results
//! (docs/projects/01b-bm25-comparison.md), so SciFact is not a fair test of it.

use std::collections::HashMap;
use std::fmt;

use crate::topk::{Hit, top_k};

/// Which BM25 formula to score with. See the module docs.
///
/// `#[default]` marks the variant that `Variant::default()` returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Variant {
    /// `rank_bm25.BM25Okapi`: Okapi IDF with the epsilon floor. The default.
    #[default]
    Okapi,
    /// Lucene / `bm25s` `method="lucene"`: `ln(1 + …)` IDF, TF part without `(k1 + 1)`.
    Lucene,
}

impl Variant {
    /// Lowercase name used on the command line and in run metadata.
    pub fn name(self) -> &'static str {
        match self {
            Variant::Okapi => "okapi",
            Variant::Lucene => "lucene",
        }
    }
}

/// BM25 tuning knobs. Defaults match `rank_bm25.BM25Okapi`.
///
/// `#[derive(Clone, Copy)]` makes this a plain value that is copied on
/// assignment, like an int in Python. That is cheap for three floats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    /// How quickly repeated words stop adding score (term-frequency saturation).
    pub k1: f64,
    /// How much long documents are penalised: 0 = not at all, 1 = fully.
    pub b: f64,
    /// Floor for negative IDFs, as a fraction of the average IDF (Okapi only).
    pub epsilon: f64,
    /// Which formula to use.
    pub variant: Variant,
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: 1.5,
            b: 0.75,
            epsilon: 0.25,
            variant: Variant::Okapi,
        }
    }
}

impl Bm25Params {
    /// Checks that every parameter is in its valid range.
    pub fn validate(&self) -> Result<(), Bm25Error> {
        let invalid = |name: &'static str, value: f64| Err(Bm25Error::InvalidParam { name, value });
        if !(self.k1.is_finite() && self.k1 >= 0.0) {
            return invalid("k1", self.k1);
        }
        // `(0.0..=1.0)` is an inclusive range, like `0 <= b <= 1` in Python.
        if !(0.0..=1.0).contains(&self.b) {
            return invalid("b", self.b);
        }
        if !(self.epsilon.is_finite() && self.epsilon >= 0.0) {
            return invalid("epsilon", self.epsilon);
        }
        Ok(())
    }
}

/// Errors from building an index.
#[derive(Debug, Clone, PartialEq)]
pub enum Bm25Error {
    /// A parameter is out of range (`k1 < 0`, `b` outside `[0, 1]`, ...).
    InvalidParam { name: &'static str, value: f64 },
    /// Document IDs are stored as `u32`, so at most ~4.29 billion documents.
    TooManyDocuments(usize),
    /// A document has more than `u32::MAX` tokens.
    DocumentTooLong { doc: usize, len: usize },
}

impl fmt::Display for Bm25Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Bm25Error::InvalidParam { name, value } => {
                write!(f, "invalid BM25 parameter {name} = {value}")
            }
            Bm25Error::TooManyDocuments(n) => write!(f, "too many documents: {n}"),
            Bm25Error::DocumentTooLong { doc, len } => {
                write!(f, "document {doc} has too many tokens: {len}")
            }
        }
    }
}

impl std::error::Error for Bm25Error {}

/// One entry in a postings list: the word appears `tf` times in document `doc`.
///
/// `u32` instead of `usize` halves the memory of each posting on 64-bit machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Posting {
    pub doc: u32,
    pub tf: u32,
}

/// Everything the index knows about one word.
#[derive(Debug, Clone)]
struct TermEntry {
    idf: f64,
    /// Sorted by `doc`, because documents are added in order.
    postings: Vec<Posting>,
    /// Token positions of every posting, back to back, ascending within each posting.
    positions: Vec<u32>,
    /// `positions[offsets[i]..offsets[i + 1]]` belongs to `postings[i]`.
    /// Always one longer than `postings`, starting with 0.
    offsets: Vec<usize>,
}

impl TermEntry {
    fn new() -> Self {
        Self {
            idf: 0.0,
            postings: Vec::new(),
            positions: Vec::new(),
            offsets: vec![0],
        }
    }
}

/// A BM25 index over a fixed set of tokenized documents.
///
/// Words are stored once in `term_ids` (word → number), and per-word data
/// lives in the `terms` vector at that number. Numbers are given out in the
/// order words are first seen, which is also the order `rank_bm25` sums IDFs.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    params: Bm25Params,
    term_ids: HashMap<String, usize>,
    terms: Vec<TermEntry>,
    /// `doc_lens[d]` = number of tokens in document `d`.
    doc_lens: Vec<u32>,
    avgdl: f64,
}

impl Bm25Index {
    /// Builds the index from already-tokenized documents.
    ///
    /// Document `i` in `docs` becomes document ID `i` in every [`Hit`].
    ///
    /// `docs: &[Vec<String>]` *borrows* the caller's data: we read it and copy
    /// each distinct word once into the index. The caller keeps ownership.
    pub fn build(docs: &[Vec<String>], params: Bm25Params) -> Result<Self, Bm25Error> {
        params.validate()?;
        // `try_from` fails instead of silently wrapping, unlike `as`.
        let num_docs =
            u32::try_from(docs.len()).map_err(|_| Bm25Error::TooManyDocuments(docs.len()))?;

        let mut term_ids: HashMap<String, usize> = HashMap::new();
        let mut terms: Vec<TermEntry> = Vec::new();
        let mut doc_lens: Vec<u32> = Vec::with_capacity(docs.len());
        let mut total_len: u64 = 0;
        // (term ID, position) for every token of the current document.
        // Reused for every document to avoid allocating a new vector each time.
        let mut doc_terms: Vec<(usize, u32)> = Vec::new();

        // `zip(0u32..)` pairs each document with its ID: 0, 1, 2, ...
        for (doc_tokens, doc_id) in docs.iter().zip(0u32..) {
            let len = u32::try_from(doc_tokens.len()).map_err(|_| Bm25Error::DocumentTooLong {
                doc: doc_id as usize,
                len: doc_tokens.len(),
            })?;
            doc_lens.push(len);
            total_len += u64::from(len);

            doc_terms.clear();
            for (token, position) in doc_tokens.iter().zip(0u32..) {
                // Look up with a borrowed `&str` first; only clone the string
                // when the word is new. Cloning on every token would be wasteful.
                let term_id = match term_ids.get(token.as_str()) {
                    Some(&id) => id,
                    None => {
                        let id = terms.len();
                        term_ids.insert(token.clone(), id);
                        terms.push(TermEntry::new());
                        id
                    }
                };
                doc_terms.push((term_id, position));
            }

            // Sorting tuples compares the first field, then the second, like
            // Python. Afterwards each word's positions are next to each other
            // and in ascending order.
            doc_terms.sort_unstable();
            // `chunk_by` splits a slice into runs of "same group" items,
            // like `itertools.groupby` in Python. Each run is one word.
            for group in doc_terms.chunk_by(|a, b| a.0 == b.0) {
                let entry = &mut terms[group[0].0];
                // The group is no longer than the document, whose length fits in u32.
                let tf = group.len() as u32;
                entry.postings.push(Posting { doc: doc_id, tf });
                entry
                    .positions
                    .extend(group.iter().map(|&(_, position)| position));
                entry.offsets.push(entry.positions.len());
            }
            // Documents are visited in increasing order, so every postings
            // list stays sorted by `doc`.
        }

        let avgdl = if num_docs == 0 {
            0.0
        } else {
            total_len as f64 / f64::from(num_docs)
        };
        compute_idf(&mut terms, f64::from(num_docs), &params);

        Ok(Self {
            params,
            term_ids,
            terms,
            doc_lens,
            avgdl,
        })
    }

    /// BM25 score of every document for `query`, indexed by document ID.
    ///
    /// Documents that contain no query word score 0.
    pub fn scores(&self, query: &[String]) -> Vec<f64> {
        let mut scores = vec![0.0_f64; self.doc_lens.len()];
        // Destructuring: pull fields out of the struct into local variables.
        let Bm25Params { k1, b, variant, .. } = self.params;
        // Okapi multiplies the TF part by (k1 + 1); Lucene does not.
        let tf_scale = match variant {
            Variant::Okapi => k1 + 1.0,
            Variant::Lucene => 1.0,
        };

        // Term-at-a-time: handle one query word fully, then the next.
        for token in query {
            // `let ... else`: skip words that are not in the index.
            let Some(&term_id) = self.term_ids.get(token.as_str()) else {
                continue;
            };
            let entry = &self.terms[term_id];
            for posting in &entry.postings {
                let doc = posting.doc as usize; // u32 → usize never loses data
                let tf = f64::from(posting.tf);
                let dl = f64::from(self.doc_lens[doc]);
                // Same operation order as rank_bm25 (and bm25s for Lucene),
                // so results match exactly.
                let numerator = tf * tf_scale;
                let denominator = tf + k1 * (1.0 - b + b * dl / self.avgdl);
                scores[doc] += entry.idf * (numerator / denominator);
            }
        }
        scores
    }

    /// The `k` best documents for `query`, best first. Only scores above 0 count.
    pub fn search(&self, query: &[String], k: usize) -> Vec<Hit> {
        top_k(&self.scores(query), k)
    }

    pub fn params(&self) -> Bm25Params {
        self.params
    }

    pub fn num_docs(&self) -> usize {
        self.doc_lens.len()
    }

    /// Number of distinct words in the index (vocabulary size).
    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }

    pub fn avgdl(&self) -> f64 {
        self.avgdl
    }

    /// IDF of `term`, or `None` if the word never appears.
    pub fn idf(&self, term: &str) -> Option<f64> {
        self.term_ids.get(term).map(|&id| self.terms[id].idf)
    }

    /// Postings list of `term`, or `None` if the word never appears.
    ///
    /// Returns a borrowed slice `&[Posting]`: a read-only view into the
    /// index, with no copying. The borrow checker guarantees the index
    /// outlives the view.
    pub fn postings(&self, term: &str) -> Option<&[Posting]> {
        self.term_ids
            .get(term)
            .map(|&id| self.terms[id].postings.as_slice())
    }

    /// Positions of `term` in document `doc`, ascending, or `None` if it is not there.
    pub fn positions(&self, term: &str, doc: u32) -> Option<&[u32]> {
        let &term_id = self.term_ids.get(term)?;
        self.positions_by_id(term_id, doc)
    }

    /// Total positions stored: one per token in the corpus.
    pub fn num_positions(&self) -> usize {
        self.terms.iter().map(|entry| entry.positions.len()).sum()
    }

    // `pub(crate)`: visible to other modules in this crate (proximity.rs),
    // but not part of the public API. Python has no such level; it is like a
    // leading underscore that the compiler actually enforces.

    /// Numeric ID of `term`, or `None` if the word never appears.
    pub(crate) fn term_id(&self, term: &str) -> Option<usize> {
        self.term_ids.get(term).copied()
    }

    /// IDF of the word with this ID.
    pub(crate) fn idf_by_id(&self, term_id: usize) -> f64 {
        self.terms[term_id].idf
    }

    /// Positions of word `term_id` in document `doc`, or `None` if it is not there.
    pub(crate) fn positions_by_id(&self, term_id: usize, doc: u32) -> Option<&[u32]> {
        let entry = &self.terms[term_id];
        // Postings are sorted by doc, so binary search finds it in O(log n),
        // like Python's `bisect`. `.ok()?` turns "not found" into `None`.
        let i = entry
            .postings
            .binary_search_by_key(&doc, |posting| posting.doc)
            .ok()?;
        Some(&entry.positions[entry.offsets[i]..entry.offsets[i + 1]])
    }
}

/// Fills in the IDF of every term: Lucene's formula, or Okapi with `rank_bm25`'s epsilon rule.
///
/// `terms: &mut [TermEntry]` is a *mutable borrow*: this function may change
/// the entries but does not own them. Only one mutable borrow can exist at a
/// time, which is how Rust rules out data races at compile time.
fn compute_idf(terms: &mut [TermEntry], num_docs: f64, params: &Bm25Params) {
    if terms.is_empty() {
        return;
    }
    if params.variant == Variant::Lucene {
        for entry in terms.iter_mut() {
            let df = entry.postings.len() as f64;
            entry.idf = (1.0 + (num_docs - df + 0.5) / (df + 0.5)).ln();
        }
        return;
    }
    let epsilon = params.epsilon;
    let mut idf_sum = 0.0;
    for entry in terms.iter_mut() {
        let df = entry.postings.len() as f64;
        // Two logs subtracted (not ln of a ratio), exactly as rank_bm25 does.
        entry.idf = (num_docs - df + 0.5).ln() - (df + 0.5).ln();
        idf_sum += entry.idf;
    }
    let floor = epsilon * (idf_sum / terms.len() as f64);
    for entry in terms.iter_mut().filter(|entry| entry.idf < 0.0) {
        entry.idf = floor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs(texts: &[&str]) -> Vec<Vec<String>> {
        texts
            .iter()
            .map(|t| t.split_whitespace().map(String::from).collect())
            .collect()
    }

    #[test]
    fn builds_postings_sorted_by_doc() {
        let index =
            Bm25Index::build(&docs(&["a b a", "b c", "a"]), Bm25Params::default()).expect("build");
        assert_eq!(index.num_docs(), 3);
        assert_eq!(index.num_terms(), 3);
        assert_eq!(
            index.postings("a"),
            Some(&[Posting { doc: 0, tf: 2 }, Posting { doc: 2, tf: 1 }][..])
        );
        assert_eq!(index.postings("missing"), None);
        assert!((index.avgdl() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn stores_positions_per_document() {
        let index =
            Bm25Index::build(&docs(&["a b a", "b c", "a"]), Bm25Params::default()).expect("build");
        assert_eq!(index.positions("a", 0), Some(&[0, 2][..]));
        assert_eq!(index.positions("a", 2), Some(&[0][..]));
        assert_eq!(index.positions("b", 1), Some(&[0][..]));
        assert_eq!(index.positions("a", 1), None);
        assert_eq!(index.positions("missing", 0), None);
        assert_eq!(index.num_positions(), 6);
    }

    #[test]
    fn empty_corpus_and_empty_query_give_no_hits() {
        let index = Bm25Index::build(&[], Bm25Params::default()).expect("build");
        assert!(index.search(&["a".to_string()], 10).is_empty());

        let index = Bm25Index::build(&docs(&["a b"]), Bm25Params::default()).expect("build");
        assert!(index.search(&[], 10).is_empty());
    }

    #[test]
    fn rejects_invalid_params() {
        for params in [
            Bm25Params {
                k1: -1.0,
                ..Bm25Params::default()
            },
            Bm25Params {
                b: 1.5,
                ..Bm25Params::default()
            },
            Bm25Params {
                epsilon: f64::NAN,
                ..Bm25Params::default()
            },
        ] {
            assert!(matches!(
                Bm25Index::build(&[], params),
                Err(Bm25Error::InvalidParam { .. })
            ));
        }
    }

    #[test]
    fn negative_idf_is_replaced_by_epsilon_floor() {
        // "x" is in 2 of 3 documents: ln(1.5) − ln(2.5) < 0.
        let index =
            Bm25Index::build(&docs(&["x y", "x z", "w"]), Bm25Params::default()).expect("build");
        let idf_x = index.idf("x").expect("x indexed");
        assert!(idf_x > 0.0, "negative IDF should be floored, got {idf_x}");
    }
}
