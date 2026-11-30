//! How Tantivy treats a query word that appears twice
//! (docs/projects/01b-bm25-comparison.md, section 9, check 2).
//! Ours and rank_bm25 count each occurrence; bm25x counts it once.

use ferrum_ir_compare::Texts;
use ferrum_ir_compare::tantivy_engine::TantivyIndex;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;

fn texts(docs: &[&str]) -> Texts {
    let tokens: Vec<Vec<String>> = docs
        .iter()
        .map(|d| d.split(' ').map(String::from).collect())
        .collect();
    Texts {
        ids: (0..docs.len()).map(|i| format!("d{i}")).collect(),
        joined: docs.iter().map(|d| d.to_string()).collect(),
        tokens,
    }
}

fn words(text: &str) -> Vec<String> {
    text.split(' ').map(String::from).collect()
}

/// Score of the top hit for a query.
fn top_score(index: &TantivyIndex, query: &str) -> f64 {
    index.search_ids(&words(query), 1).expect("search")[0].1
}

#[test]
fn repeated_term_query_clauses_add_up() {
    let index = TantivyIndex::build(&texts(&["cat dog", "cat cat bird", "fish", "eel", "owl"]))
        .expect("build");
    let once = top_score(&index, "cat");
    let twice = top_score(&index, "cat cat");
    assert!(
        (twice / once - 2.0).abs() < 1e-6,
        "once {once}, twice {twice}"
    );
}

#[test]
fn query_parser_drops_repeated_words() {
    let index = TantivyIndex::build(&texts(&["cat dog", "cat cat bird", "fish", "eel", "owl"]))
        .expect("build");
    let parser = QueryParser::for_index(&index.index, vec![index.body]);
    let score = |text: &str| -> f32 {
        let query = parser.parse_query(text).expect("parse");
        let collector = TopDocs::with_limit(1).order_by_score();
        index.searcher.search(&query, &collector).expect("search")[0].0
    };
    let (once, twice) = (score("cat"), score("cat cat"));
    // Observed (tantivy 0.27.0): the parser de-duplicates, so "cat cat" scores like "cat".
    // Matched mode therefore builds the BooleanQuery itself (see the test above).
    assert!((twice - once).abs() < 1e-6, "once {once}, twice {twice}");
}
