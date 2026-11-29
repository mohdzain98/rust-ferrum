//! Criterion benchmarks for BM25 on BEIR SciFact.
//!
//! Run with `make bench` (or `cargo bench -p ferrum-ir-bm25`). Needs
//! `data/scifact/` from `make data`; without it, the benchmarks are skipped.
//!
//! Three query strategies run over the same 300 test queries:
//! - **exhaustive**: the simple baseline. Scores every document for every query
//!   word, the way Python `rank_bm25` does, but in Rust. It answers "how much of
//!   the speed-up over Python comes from the inverted index, not the language?"
//! - **inverted index**: plain BM25 from this crate.
//! - **index + proximity**: BM25 plus the proximity twist, alpha = 0.05.
//!
//! Each criterion iteration runs all 300 queries (tokenize + score + top 100),
//! so time per iteration / 300 = mean time per query.
//!
//! Criterion repeats each measurement many times and reports a confidence
//! interval, unlike the single timed pass in `python/run.py`.

use std::collections::HashMap;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use ferrum_ir_bm25::{Bm25Index, Bm25Params, Hit, ProximityParams, top_k};
use ferrum_ir_common::beir::{Document, Query, load_corpus, load_queries};
use ferrum_ir_common::tokenizer::tokenize;

/// Hits kept per query, same as `bm25 search`.
const K: usize = 100;
/// The proximity weight chosen on the train split (experiments/bm25-proximity).
const ALPHA: f64 = 0.05;

/// Simple baseline: score every document for every query word, like `rank_bm25`.
///
/// `'a` is a lifetime: the per-document maps borrow their keys (`&'a str`)
/// from the tokenized corpus instead of copying every word. The compiler
/// checks that the corpus outlives this struct.
struct Exhaustive<'a> {
    index: &'a Bm25Index,
    doc_tfs: Vec<HashMap<&'a str, u32>>,
    doc_lens: Vec<f64>,
}

impl<'a> Exhaustive<'a> {
    fn new(index: &'a Bm25Index, docs: &'a [Vec<String>]) -> Self {
        let doc_tfs = docs
            .iter()
            .map(|tokens| {
                let mut tfs = HashMap::new();
                for token in tokens {
                    *tfs.entry(token.as_str()).or_insert(0) += 1;
                }
                tfs
            })
            .collect();
        let doc_lens = docs.iter().map(|tokens| tokens.len() as f64).collect();
        Self {
            index,
            doc_tfs,
            doc_lens,
        }
    }

    /// Same formula and operation order as `Bm25Index::scores`, but visits every document.
    fn search(&self, query: &[String], k: usize) -> Vec<Hit> {
        let Bm25Params { k1, b, .. } = self.index.params();
        let avgdl = self.index.avgdl();
        let mut scores = vec![0.0_f64; self.doc_tfs.len()];
        for token in query {
            // rank_bm25 uses IDF 0 for unknown words.
            let idf = self.index.idf(token).unwrap_or(0.0);
            for ((score, tfs), &dl) in scores.iter_mut().zip(&self.doc_tfs).zip(&self.doc_lens) {
                let tf = f64::from(tfs.get(token.as_str()).copied().unwrap_or(0));
                *score += idf * (tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl)));
            }
        }
        top_k(&scores, k)
    }
}

fn data_dir() -> PathBuf {
    // Benches run with the crate folder as working directory, so build the
    // path from the manifest location instead.
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/scifact")
}

/// Loads SciFact, or returns `None` (and the benchmarks are skipped) if it is missing.
fn load() -> Option<(Vec<Document>, Vec<Query>)> {
    let dir = data_dir();
    match (
        load_corpus(&dir.join("corpus.jsonl")),
        load_queries(&dir.join("queries.test.jsonl")),
    ) {
        (Ok(docs), Ok(queries)) => Some((docs, queries)),
        (Err(err), _) | (_, Err(err)) => {
            eprintln!("skipping benchmarks: {err} (run `make data` first)");
            None
        }
    }
}

fn benchmarks(c: &mut Criterion) {
    let Some((docs, queries)) = load() else {
        return;
    };
    let texts: Vec<String> = docs.iter().map(Document::indexed_text).collect();
    let tokenized: Vec<Vec<String>> = texts.iter().map(|text| tokenize(text)).collect();
    let params = Bm25Params::default();
    let index = Bm25Index::build(&tokenized, params).expect("SciFact builds");
    let exhaustive = Exhaustive::new(&index, &tokenized);
    let proximity = ProximityParams::new(ALPHA);

    // Sanity check before timing: the baseline must return exactly the same results.
    for query in &queries {
        let tokens = tokenize(&query.text);
        assert_eq!(
            exhaustive.search(&tokens, K),
            index.search(&tokens, K),
            "exhaustive and inverted index disagree on query {}",
            query.id
        );
    }

    let mut build = c.benchmark_group("index_build");
    build.sample_size(20);
    build.bench_function("tokenize + build", |b| {
        b.iter(|| {
            let tokenized: Vec<Vec<String>> = texts.iter().map(|text| tokenize(text)).collect();
            Bm25Index::build(black_box(&tokenized), params)
        })
    });
    build.bench_function("build only", |b| {
        b.iter(|| Bm25Index::build(black_box(&tokenized), params))
    });
    build.finish();

    let mut search = c.benchmark_group("query_scifact_test");
    // Report throughput in queries per second as well as time per iteration.
    search.throughput(Throughput::Elements(queries.len() as u64));
    // The exhaustive baseline takes ~0.75 s per iteration: 10 samples need ~8 s.
    search.sample_size(10);
    search.measurement_time(Duration::from_secs(10));
    // `black_box` stops the compiler from optimising away work whose result is unused.
    search.bench_function("exhaustive (rank_bm25-style)", |b| {
        b.iter(|| {
            for query in &queries {
                black_box(exhaustive.search(&tokenize(&query.text), K));
            }
        })
    });
    search.bench_function("inverted index", |b| {
        b.iter(|| {
            for query in &queries {
                black_box(index.search(&tokenize(&query.text), K));
            }
        })
    });
    search.bench_function("inverted index + proximity", |b| {
        b.iter(|| {
            for query in &queries {
                black_box(index.search_with_proximity(&tokenize(&query.text), K, &proximity));
            }
        })
    });
    search.finish();
}

criterion_group!(benches, benchmarks);
criterion_main!(benches);
