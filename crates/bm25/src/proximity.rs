//! The twist: a bonus when query words occur close together in a document.
//!
//! # The idea
//!
//! BM25 treats a document as a bag of words. "vitamin D deficiency" scores the
//! same whether the three words form one phrase or are scattered across the
//! abstract. A proximity bonus rewards documents where query words sit near
//! each other, which often means they are talking about the same thing.
//!
//! # The formula
//!
//! For each pair of *distinct* query words `a`, `b` that both occur in
//! document `d`, let `dist(a, b)` be the smallest gap between any occurrence
//! of `a` and any occurrence of `b` (adjacent words have gap 1). Then
//!
//! ```text
//! bonus(q, d) = Σ over pairs with dist(a, b) ≤ window:  max(0, min(idf(a), idf(b))) / dist(a, b)²
//! score(q, d) = bm25(q, d) + alpha · bonus(q, d)
//! ```
//!
//! - `1 / dist²` follows Rasolofo & Savoy (2003): close pairs count a lot,
//!   pairs a few words apart count little, and pairs beyond `window` count nothing.
//! - Weighting by the *smaller* IDF of the pair keeps common words from adding
//!   much: "of the" next to each other should not matter.
//! - Only the BM25 top `candidates` documents are re-scored. That keeps it
//!   fast, and the bonus can only reorder documents BM25 already found.

use crate::index::{Bm25Error, Bm25Index};
use crate::topk::{Hit, sort_hits, top_k};

/// Default maximum gap, in tokens, for a pair of words to earn a bonus.
pub const DEFAULT_WINDOW: u32 = 5;
/// Default number of BM25 results that get re-scored.
pub const DEFAULT_CANDIDATES: usize = 100;

/// Settings for the proximity bonus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProximityParams {
    /// Weight of the bonus; 0 gives plain BM25 order.
    pub alpha: f64,
    /// Largest gap between two words that still earns a bonus.
    pub window: u32,
    /// How many BM25 results to re-score.
    pub candidates: usize,
}

impl ProximityParams {
    /// Bonus weight `alpha` with the default window and candidate count.
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            window: DEFAULT_WINDOW,
            candidates: DEFAULT_CANDIDATES,
        }
    }

    /// Checks that every setting is in its valid range.
    pub fn validate(&self) -> Result<(), Bm25Error> {
        if !(self.alpha.is_finite() && self.alpha >= 0.0) {
            return Err(Bm25Error::InvalidParam {
                name: "proximity alpha",
                value: self.alpha,
            });
        }
        if self.window == 0 {
            return Err(Bm25Error::InvalidParam {
                name: "window",
                value: 0.0,
            });
        }
        if self.candidates == 0 {
            return Err(Bm25Error::InvalidParam {
                name: "candidates",
                value: 0.0,
            });
        }
        Ok(())
    }
}

/// A query word that exists in the index: its ID and IDF.
#[derive(Debug, Clone, Copy)]
struct QueryTerm {
    id: usize,
    idf: f64,
}

// A second `impl` block for the same type, in a different file. Rust lets you
// spread methods over several blocks, so the twist lives apart from the baseline.
impl Bm25Index {
    /// BM25 search, then re-score the top `candidates` with the proximity bonus.
    ///
    /// Returns the best `k` after re-scoring. With `alpha = 0` the result is
    /// the same as [`Bm25Index::search`].
    pub fn search_with_proximity(
        &self,
        query: &[String],
        k: usize,
        params: &ProximityParams,
    ) -> Vec<Hit> {
        let terms = self.query_terms(query);
        let mut hits = top_k(&self.scores(query), params.candidates.max(k));
        // `iter_mut` hands out `&mut Hit`, so we can update each score in place.
        for hit in hits.iter_mut() {
            hit.score += params.alpha * self.bonus(&terms, hit.doc, params.window);
        }
        sort_hits(&mut hits);
        hits.truncate(k);
        hits
    }

    /// Proximity bonus of document `doc` for `query`, before multiplying by alpha.
    pub fn proximity_bonus(&self, query: &[String], doc: u32, window: u32) -> f64 {
        self.bonus(&self.query_terms(query), doc, window)
    }

    /// Distinct query words that are in the index, in query order.
    fn query_terms(&self, query: &[String]) -> Vec<QueryTerm> {
        let mut terms: Vec<QueryTerm> = Vec::new();
        for token in query {
            let Some(id) = self.term_id(token) else {
                continue;
            };
            // Queries are short, so a linear scan beats building a HashSet.
            if terms.iter().all(|term| term.id != id) {
                terms.push(QueryTerm {
                    id,
                    idf: self.idf_by_id(id),
                });
            }
        }
        terms
    }

    fn bonus(&self, terms: &[QueryTerm], doc: u32, window: u32) -> f64 {
        // `filter_map` keeps only the words present in this document, pairing
        // each with a borrowed view of its positions (no copying).
        let present: Vec<(f64, &[u32])> = terms
            .iter()
            .filter_map(|term| {
                self.positions_by_id(term.id, doc)
                    .map(|positions| (term.idf, positions))
            })
            .collect();

        let mut bonus = 0.0;
        for (i, &(idf_a, positions_a)) in present.iter().enumerate() {
            // `present[i + 1..]` is a slice of the remaining words, so each
            // pair is visited once, like `itertools.combinations(present, 2)`.
            for &(idf_b, positions_b) in &present[i + 1..] {
                let gap = min_gap(positions_a, positions_b);
                if gap <= window {
                    let gap = f64::from(gap);
                    // rank_bm25's IDF floor can be negative when the average
                    // IDF is negative (tiny corpora). A closeness *bonus*
                    // should never subtract, so clamp the weight at 0.
                    let weight = idf_a.min(idf_b).max(0.0);
                    bonus += weight / (gap * gap);
                }
            }
        }
        bonus
    }
}

/// Smallest `|x − y|` with `x` from `a` and `y` from `b`; both must be ascending.
///
/// Two-pointer walk: always advance the pointer at the smaller value, because
/// moving the larger one could only widen the gap. Runs in `O(len(a) + len(b))`
/// instead of checking every pair. Returns `u32::MAX` if either list is empty.
pub fn min_gap(a: &[u32], b: &[u32]) -> u32 {
    let (mut i, mut j) = (0, 0);
    let mut best = u32::MAX;
    while i < a.len() && j < b.len() {
        best = best.min(a[i].abs_diff(b[j]));
        if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::Bm25Params;

    fn tokens(text: &str) -> Vec<String> {
        text.split_whitespace().map(String::from).collect()
    }

    fn index(texts: &[&str]) -> Bm25Index {
        let docs: Vec<Vec<String>> = texts.iter().map(|t| tokens(t)).collect();
        Bm25Index::build(&docs, Bm25Params::default()).expect("build")
    }

    #[test]
    fn min_gap_cases() {
        assert_eq!(min_gap(&[1, 10], &[4, 12]), 2);
        assert_eq!(min_gap(&[5], &[6]), 1);
        assert_eq!(min_gap(&[0, 100], &[50]), 50);
        assert_eq!(min_gap(&[], &[3]), u32::MAX);
    }

    #[test]
    fn adjacent_words_beat_distant_words() {
        // Same words and length in both documents; only the distance differs.
        // Filler documents keep "red" and "apple" rare, so their IDF is positive.
        let index = index(&[
            "x red apple y y y y y y",
            "red y y y y y y apple x",
            "z",
            "z",
            "z",
            "z",
        ]);
        let query = tokens("red apple");
        let near = index.proximity_bonus(&query, 0, 5);
        let far = index.proximity_bonus(&query, 1, 5);
        assert!(near > 0.0);
        assert_eq!(far, 0.0, "gap 7 is outside window 5");

        let plain = index.search(&query, 2);
        assert_eq!(
            plain[0].score, plain[1].score,
            "BM25 cannot tell them apart"
        );
        let boosted = index.search_with_proximity(&query, 2, &ProximityParams::new(1.0));
        assert_eq!(boosted[0].doc, 0);
    }

    #[test]
    fn bonus_is_min_idf_over_gap_squared() {
        let index = index(&["a b c", "a x x c", "q", "q", "q"]);
        let idf_a = index.idf("a").expect("a");
        let idf_c = index.idf("c").expect("c");
        // In doc 1, "a" (position 0) and "c" (position 3) are 3 apart.
        let expected = idf_a.min(idf_c) / 9.0;
        let bonus = index.proximity_bonus(&tokens("a c"), 1, 5);
        assert!((bonus - expected).abs() < 1e-12);
    }

    #[test]
    fn negative_idf_never_gives_negative_bonus() {
        // Every word is in most documents, so all IDFs (and their floor) are negative.
        let index = index(&["a b", "a b", "a b"]);
        assert_eq!(index.proximity_bonus(&tokens("a b"), 0, 5), 0.0);
    }

    #[test]
    fn repeated_query_words_count_once() {
        let index = index(&["a b", "q", "q"]);
        assert_eq!(
            index.proximity_bonus(&tokens("a b"), 0, 5),
            index.proximity_bonus(&tokens("a a b b"), 0, 5)
        );
    }

    #[test]
    fn alpha_zero_matches_plain_search() {
        let index = index(&["a b c", "c b a x", "a x x x b", "b"]);
        let query = tokens("a b");
        assert_eq!(
            index.search_with_proximity(&query, 3, &ProximityParams::new(0.0)),
            index.search(&query, 3)
        );
    }

    #[test]
    fn rejects_invalid_settings() {
        assert!(ProximityParams::new(-1.0).validate().is_err());
        let zero_window = ProximityParams {
            window: 0,
            ..ProximityParams::new(1.0)
        };
        assert!(zero_window.validate().is_err());
        assert!(ProximityParams::new(0.5).validate().is_ok());
    }
}
