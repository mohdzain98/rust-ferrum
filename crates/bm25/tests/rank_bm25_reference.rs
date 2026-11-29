//! Scores checked against Python `rank_bm25` 0.2.2 (`BM25Okapi`).
//!
//! The expected values were produced by running, in `python/.venv`:
//! ```python
//! from rank_bm25 import BM25Okapi
//! corpus = [s.split() for s in [
//!     "the cat sat on the mat", "the dog sat", "a cat and a dog played", "the bird", "fish swim"]]
//! m = BM25Okapi(corpus)            # k1=1.5, b=0.75, epsilon=0.25
//! m.get_scores("the cat cat dog".split())
//! ```
//! The full SciFact comparison runs in `python/run.py`.

use ferrum_ir_bm25::{Bm25Index, Bm25Params};

const CORPUS: [&str; 5] = [
    "the cat sat on the mat",
    "the dog sat",
    "a cat and a dog played",
    "the bird",
    "fish swim",
];

fn split(text: &str) -> Vec<String> {
    text.split_whitespace().map(String::from).collect()
}

fn index(params: Bm25Params) -> Bm25Index {
    let docs: Vec<Vec<String>> = CORPUS.iter().map(|t| split(t)).collect();
    Bm25Index::build(&docs, params).expect("valid params")
}

/// Fails if any score differs from the reference by more than 1e-12 relative.
fn assert_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (doc, (a, e)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 1e-12 * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= tolerance,
            "doc {doc}: got {a:?}, rank_bm25 gives {e:?}"
        );
    }
}

#[test]
fn corpus_statistics_match() {
    let index = index(Bm25Params::default());
    assert_eq!(index.avgdl(), 3.8);
    assert_eq!(index.idf("cat"), Some(0.33647223662121295));
    assert_eq!(index.idf("bird"), Some(1.0986122886681098));
    // "the" is in 3 of 5 docs → negative IDF → floored to 0.25 × average IDF.
    assert_eq!(index.idf("the"), Some(0.1971217246372355));
}

#[test]
fn repeated_query_words_and_epsilon_floor() {
    let index = index(Bm25Params::default());
    assert_scores(
        &index.scores(&split("the cat cat dog")),
        &[
            0.7712806938352421,
            0.5894351897622394,
            0.800789874213325,
            0.2505225931844465,
            0.0,
        ],
    );
}

#[test]
fn single_word_queries() {
    let index = index(Bm25Params::default());
    assert_scores(
        &index.scores(&split("cat")),
        &[0.26692995807110836, 0.0, 0.26692995807110836, 0.0, 0.0],
    );
    assert_scores(
        &index.scores(&split("the")),
        &[
            0.23742077769302528,
            0.21775074233182987,
            0.0,
            0.2505225931844465,
            0.0,
        ],
    );
    assert_scores(&index.scores(&split("zebra")), &[0.0; 5]);
}

#[test]
fn custom_k1_and_b() {
    let index = index(Bm25Params {
        k1: 1.2,
        b: 0.5,
        epsilon: 0.25,
    });
    assert_scores(
        &index.scores(&split("cat dog")),
        &[
            0.2905896589001385,
            0.35696800737986556,
            0.581179317800277,
            0.0,
            0.0,
        ],
    );
}

#[test]
fn search_ranks_by_score() {
    let index = index(Bm25Params::default());
    let docs: Vec<u32> = index
        .search(&split("the cat cat dog"), 3)
        .iter()
        .map(|hit| hit.doc)
        .collect();
    assert_eq!(docs, [2, 0, 1]);
}

#[test]
fn zero_idf_word_gives_no_hits() {
    // With 4 documents, a word in 2 of them has IDF ln(2.5) − ln(2.5) = 0 exactly.
    // rank_bm25 does not floor 0 (only negatives), so every score is 0 → no hits.
    let docs: Vec<Vec<String>> = ["the cat sat", "the dog", "a cat", "a bird"]
        .iter()
        .map(|t| split(t))
        .collect();
    let index = Bm25Index::build(&docs, Bm25Params::default()).expect("build");
    assert_eq!(index.idf("cat"), Some(0.0));
    assert!(index.search(&split("cat"), 10).is_empty());
}
