//! Picking the best `k` documents from a score array.
//!
//! Sorting all `N` scores costs `O(N log N)`. We only need the top `k`, so we
//! first *partition* (`select_nth_unstable_by`, `O(N)` on average): it moves
//! the `k` best to the front in no particular order. Then we sort just those
//! `k`. Python's `np.argpartition` followed by a sort does the same thing.

use std::cmp::Ordering;

/// One search result: document ID and its score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub doc: u32,
    pub score: f64,
}

/// The `k` highest-scoring documents, best first.
///
/// - Only scores above 0 are returned (a document with no query words scores 0).
/// - Equal scores are ordered by lower document ID, so output is reproducible
///   and matches the Python baseline.
pub fn top_k(scores: &[f64], k: usize) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let mut hits: Vec<Hit> = scores
        .iter()
        .zip(0u32..)
        // `NaN > 0.0` is false, so NaN scores are dropped here too.
        .filter(|(score, _)| **score > 0.0)
        .map(|(&score, doc)| Hit { doc, score })
        .collect();

    if hits.len() > k {
        hits.select_nth_unstable_by(k - 1, rank_order);
        hits.truncate(k);
    }
    sort_hits(&mut hits);
    hits
}

/// Sorts hits best first: higher score, then lower document ID.
///
/// Takes `&mut [Hit]`, a mutable borrow of a slice, so it works on a `Vec`
/// or on part of one, sorting in place like Python's `list.sort()`.
pub fn sort_hits(hits: &mut [Hit]) {
    hits.sort_unstable_by(rank_order);
}

/// "Better hit first": higher score, then lower document ID.
///
/// `f64` does not implement `Ord` because NaN is not comparable to anything.
/// `total_cmp` gives floats a total order so they can be sorted.
fn rank_order(a: &Hit, b: &Hit) -> Ordering {
    b.score.total_cmp(&a.score).then(a.doc.cmp(&b.doc))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs(hits: &[Hit]) -> Vec<u32> {
        hits.iter().map(|h| h.doc).collect()
    }

    #[test]
    fn returns_best_first_and_drops_non_positive() {
        let hits = top_k(&[0.5, 0.0, 2.0, -1.0, 1.0], 10);
        assert_eq!(docs(&hits), [2, 4, 0]);
    }

    #[test]
    fn ties_go_to_lower_doc_id() {
        let hits = top_k(&[1.0, 3.0, 1.0, 3.0, 1.0], 3);
        assert_eq!(docs(&hits), [1, 3, 0]);
    }

    #[test]
    fn k_zero_and_k_larger_than_input() {
        assert!(top_k(&[1.0, 2.0], 0).is_empty());
        assert_eq!(top_k(&[1.0, 2.0], 50).len(), 2);
    }

    #[test]
    fn nan_scores_are_ignored() {
        assert_eq!(docs(&top_k(&[f64::NAN, 1.0], 5)), [1]);
    }
}
