//! Benchmark adapter for the Rust BM25 libraries in the comparison.
//!
//! One program runs one library on one dataset and writes a run file plus
//! metadata. The command line, timing protocol and file formats are shared with
//! the Python, Go and Node adapters (`docs/formats.md`, section 7):
//!
//! 1. load the input files (not timed);
//! 2. build the index `--build-repeats` times, timing each build;
//! 3. one untimed warm-up pass over all queries;
//! 4. `--timed-passes` timed passes; a query's latency is the median over passes;
//! 5. the overhead probe: 200 calls with a query word that is not in the index.
//!
//! A query's clock stops when the library's own top `k` exists. Mapping
//! document positions to IDs and writing JSON happen after the clock stops.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use bm25::{Embedder, EmbedderBuilder, Scorer, Tokenizer};
use clap::{Parser, ValueEnum};
use ferrum_ir_bm25::{Bm25Index, Bm25Params, Variant};
use ferrum_ir_compare::tantivy_engine::{self, TantivyIndex};
use ferrum_ir_compare::{AppResult, Texts};
use serde::Serialize;

/// A word that occurs in no corpus, for the per-call overhead probe.
const UNKNOWN_WORD: &str = "zzqqxxnotaword";
const OVERHEAD_CALLS: usize = 200;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Library {
    /// This repo's `ferrum-ir-bm25`.
    Ours,
    /// This repo's `ferrum-ir-bm25` with `Variant::Lucene` (added after SciFact test results).
    OursLucene,
    /// The `bm25` crate.
    Bm25,
    /// The `bm25x` crate as published (multi-threaded index build).
    Bm25x,
    /// `bm25x` with its thread pool patched to one thread.
    Bm25x1thread,
    /// The `tantivy` crate (k1 = 1.2, b = 0.75 are fixed).
    Tantivy,
}

impl Library {
    /// System name used in results tables.
    fn system(self) -> &'static str {
        match self {
            Library::Ours => "ours",
            Library::OursLucene => "ours-lucene",
            Library::Bm25 => "bm25-crate",
            Library::Bm25x => "bm25x",
            Library::Bm25x1thread => "bm25x-1thread",
            Library::Tantivy => "tantivy",
        }
    }

    /// (library name, pinned version); must match `Cargo.toml`.
    fn package(self) -> (&'static str, &'static str) {
        match self {
            Library::Ours | Library::OursLucene => ("ferrum-ir-bm25", "0.1.0"),
            Library::Bm25 => ("bm25", "2.3.2"),
            Library::Bm25x => ("bm25x", "0.3.1"),
            Library::Bm25x1thread => ("bm25x", "0.3.1 (patched: 1 thread)"),
            Library::Tantivy => ("tantivy", "0.27.0"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Matched,
    Defaults,
}

#[derive(Parser)]
#[command(name = "compare-rust")]
struct Args {
    #[arg(long, value_enum)]
    library: Library,
    #[arg(long, value_enum)]
    mode: Mode,
    /// Matched mode: token file of the corpus ({"id", "tokens"} per line).
    #[arg(long)]
    corpus: PathBuf,
    /// Matched mode: token file of the queries.
    #[arg(long)]
    queries: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 100)]
    k: usize,
    #[arg(long)]
    k1: Option<f64>,
    #[arg(long)]
    b: Option<f64>,
    #[arg(long, default_value_t = 5)]
    timed_passes: usize,
    #[arg(long, default_value_t = 3)]
    build_repeats: usize,
    /// One build and one pass, no output: for peak-memory measurement.
    #[arg(long)]
    memory_run: bool,
    /// Load the inputs and exit: the baseline for peak-memory measurement.
    #[arg(long)]
    load_only: bool,
}

/// Splits on single spaces: recovers our tokens from the joined text exactly.
struct SpaceTokenizer;

impl Tokenizer for SpaceTokenizer {
    fn tokenize(&self, input_text: &str) -> Vec<String> {
        input_text
            .split(' ')
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .collect()
    }
}

/// A built index of one of the libraries.
///
/// An `enum` holding different types is Rust's way to say "one of these":
/// like a Python `Union`, but `match` must handle every case.
enum Engine {
    Ours(Bm25Index),
    Bm25 {
        embedder: Embedder<u32, SpaceTokenizer>,
        scorer: Scorer<u32>,
    },
    Bm25x(bm25x::BM25),
    Bm25x1thread(bm25x_1thread::BM25),
    Tantivy(TantivyIndex),
}

/// A hit as a library returns it: an array position, or (Tantivy) a string ID
/// read from its doc store inside the timed region.
#[derive(Clone)]
enum HitRef {
    Position(usize),
    Id(String),
}

impl Engine {
    fn build(library: Library, docs: &Texts, k1: f64, b: f64) -> AppResult<Self> {
        Ok(match library {
            Library::Ours | Library::OursLucene => Engine::Ours(Bm25Index::build(
                &docs.tokens,
                Bm25Params {
                    k1,
                    b,
                    variant: if library == Library::OursLucene {
                        Variant::Lucene
                    } else {
                        Variant::Okapi
                    },
                    ..Bm25Params::default()
                },
            )?),
            Library::Bm25 => {
                let corpus: Vec<&str> = docs.joined.iter().map(String::as_str).collect();
                let embedder =
                    EmbedderBuilder::<u32, SpaceTokenizer>::with_tokenizer_and_fit_to_corpus(
                        SpaceTokenizer,
                        &corpus,
                    )
                    .k1(k1 as f32)
                    .b(b as f32)
                    .build();
                let mut scorer = Scorer::<u32>::new();
                for (doc, text) in (0u32..).zip(&docs.joined) {
                    scorer.upsert(&doc, embedder.embed(text));
                }
                Engine::Bm25 { embedder, scorer }
            }
            Library::Bm25x => {
                let mut index = bm25x::BM25::with_tokenizer(
                    bm25x::Method::Lucene,
                    k1 as f32,
                    b as f32,
                    0.5,
                    bm25x::TokenizerMode::Plain,
                    false,
                );
                let corpus: Vec<&str> = docs.joined.iter().map(String::as_str).collect();
                index.add(&corpus)?;
                Engine::Bm25x(index)
            }
            Library::Bm25x1thread => {
                let mut index = bm25x_1thread::BM25::with_tokenizer(
                    bm25x_1thread::Method::Lucene,
                    k1 as f32,
                    b as f32,
                    0.5,
                    bm25x_1thread::TokenizerMode::Plain,
                    false,
                );
                let corpus: Vec<&str> = docs.joined.iter().map(String::as_str).collect();
                index.add(&corpus)?;
                Engine::Bm25x1thread(index)
            }
            Library::Tantivy => Engine::Tantivy(TantivyIndex::build(docs)?),
        })
    }

    /// Top `k` hits with scores, in the library's own order.
    fn search(&self, tokens: &[String], joined: &str, k: usize) -> AppResult<Vec<(HitRef, f64)>> {
        let positions = |hits: Vec<(usize, f64)>| {
            hits.into_iter()
                .map(|(doc, score)| (HitRef::Position(doc), score))
                .collect()
        };
        Ok(match self {
            Engine::Ours(index) => positions(
                index
                    .search(tokens, k)
                    .into_iter()
                    .map(|hit| (hit.doc as usize, hit.score))
                    .collect(),
            ),
            Engine::Bm25 { embedder, scorer } => positions(
                scorer
                    .matches(&embedder.embed(joined))
                    .into_iter()
                    .take(k)
                    .map(|hit| (hit.id as usize, f64::from(hit.score)))
                    .collect(),
            ),
            Engine::Bm25x(index) => positions(
                index
                    .search(joined, k)
                    .into_iter()
                    .map(|hit| (hit.index, f64::from(hit.score)))
                    .collect(),
            ),
            Engine::Bm25x1thread(index) => positions(
                index
                    .search(joined, k)
                    .into_iter()
                    .map(|hit| (hit.index, f64::from(hit.score)))
                    .collect(),
            ),
            Engine::Tantivy(index) => index
                .search_ids(tokens, k)?
                .into_iter()
                .map(|(id, score)| (HitRef::Id(id), score))
                .collect(),
        })
    }
}

#[derive(Serialize)]
struct RunHit<'a> {
    doc_id: &'a str,
    rank: usize,
    score: f64,
}

#[derive(Serialize)]
struct RunLine<'a> {
    query_id: &'a str,
    latency_us: f64,
    latency_runs_us: Vec<f64>,
    hits: Vec<RunHit<'a>>,
}

#[derive(Serialize)]
struct Meta {
    system: &'static str,
    library: &'static str,
    library_version: &'static str,
    runtime: String,
    mode: &'static str,
    params: serde_json::Value,
    tokenizer: &'static str,
    num_docs: usize,
    num_queries: usize,
    index_build_ms: f64,
    index_build_runs_ms: Vec<f64>,
    timed_passes: usize,
    pass_total_ms: Vec<f64>,
    overhead_us: f64,
    notes: Vec<String>,
}

/// Median of a non-empty list (mean of the middle two for even lengths).
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

fn run(args: &Args) -> AppResult {
    if args.mode == Mode::Defaults {
        return Err("defaults mode is not implemented yet (stage 1 is matched only)".into());
    }
    let (k1, b) = (args.k1.unwrap_or(1.5), args.b.unwrap_or(0.75));
    let docs = Texts::load(&args.corpus)?;
    let queries = Texts::load(&args.queries)?;
    if args.load_only {
        return Ok(());
    }

    let build_repeats = if args.memory_run {
        1
    } else {
        args.build_repeats.max(1)
    };
    let mut build_ms = Vec::new();
    let mut engine: Option<Engine> = None;
    for _ in 0..build_repeats {
        // Free the previous index first, so two never exist at once.
        // `take()` moves the value out and leaves `None` behind.
        drop(engine.take());
        let started = Instant::now();
        let built = Engine::build(args.library, &docs, k1, b)?;
        build_ms.push(started.elapsed().as_secs_f64() * 1e3);
        engine = Some(built);
    }
    let engine = engine.ok_or("no index was built")?;

    let search = |q: usize| engine.search(&queries.tokens[q], &queries.joined[q], args.k);
    if args.memory_run {
        for q in 0..queries.ids.len() {
            std::hint::black_box(search(q)?);
        }
        return Ok(());
    }

    // Warm-up pass, untimed.
    for q in 0..queries.ids.len() {
        std::hint::black_box(search(q)?);
    }
    let mut latencies = vec![Vec::with_capacity(args.timed_passes); queries.ids.len()];
    let mut pass_total_ms = Vec::new();
    let mut last_hits = vec![Vec::new(); queries.ids.len()];
    for _ in 0..args.timed_passes.max(1) {
        let pass_started = Instant::now();
        for q in 0..queries.ids.len() {
            let started = Instant::now();
            let hits = search(q)?;
            latencies[q].push(started.elapsed().as_secs_f64() * 1e6);
            last_hits[q] = hits;
        }
        pass_total_ms.push(pass_started.elapsed().as_secs_f64() * 1e3);
    }

    let probe_tokens = vec![UNKNOWN_WORD.to_string()];
    let mut probe_us = Vec::with_capacity(OVERHEAD_CALLS);
    for _ in 0..OVERHEAD_CALLS {
        let started = Instant::now();
        std::hint::black_box(engine.search(&probe_tokens, UNKNOWN_WORD, args.k)?);
        probe_us.push(started.elapsed().as_secs_f64() * 1e6);
    }

    let mut out = BufWriter::new(File::create(&args.out)?);
    for (q, hits) in last_hits.iter().enumerate() {
        let line = RunLine {
            query_id: &queries.ids[q],
            latency_us: median(&latencies[q]),
            latency_runs_us: latencies[q].clone(),
            hits: hits
                .iter()
                .enumerate()
                .map(|(i, (hit, score))| RunHit {
                    doc_id: match hit {
                        HitRef::Position(doc) => &docs.ids[*doc],
                        HitRef::Id(id) => id,
                    },
                    rank: i + 1,
                    score: *score,
                })
                .collect(),
        };
        serde_json::to_writer(&mut out, &line)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;

    let (library, library_version) = args.library.package();
    let mut notes = Vec::new();
    let mut params = serde_json::json!({ "k1": k1, "b": b, "k": args.k });
    match args.library {
        Library::Ours => {
            params["epsilon"] = serde_json::json!(0.25);
            params["variant"] = serde_json::json!("okapi");
        }
        Library::OursLucene => {
            params["variant"] = serde_json::json!("lucene");
            notes.push("Lucene variant, added after seeing SciFact test results".to_string());
        }
        Library::Bm25 => notes
            .push("words hashed to u32 (collisions possible); f32 scores; Lucene IDF".to_string()),
        Library::Bm25x | Library::Bm25x1thread => {
            params["method"] = serde_json::json!("lucene");
            notes.push(
                "Plain tokenizer on joined tokens; repeated query words count once; f32 scores"
                    .to_string(),
            );
            if args.library == Library::Bm25x {
                notes.push("index build uses its own multi-threaded pool".to_string());
            }
        }
        Library::Tantivy => {
            params["method"] = serde_json::json!("lucene, (1 + k1) factor kept");
            if let Engine::Tantivy(index) = &engine {
                params["segments_after_commit"] = serde_json::json!(index.segments_after_commit);
                params["segments_searched"] = serde_json::json!(index.segments_searched);
            }
            params["writer_memory_bytes"] = serde_json::json!(tantivy_engine::WRITER_MEMORY_BYTES);
            params["cargo_features"] = serde_json::json!(tantivy_engine::FEATURES);
            params["executor"] = serde_json::json!("default single thread");
            notes.push("pre-tokenized docs; freqs only, no positions; NoMergePolicy + explicit merge to one segment (merge timed)".to_string());
            notes.push(
                "query timing includes reading each hit's string doc ID from the doc store"
                    .to_string(),
            );
            notes.push(
                "document lengths quantized to 1 byte (fieldnorm); f32 scores = Lucene x 2.2"
                    .to_string(),
            );
        }
    }
    let meta = Meta {
        system: args.library.system(),
        library,
        library_version,
        runtime: "rust (release build)".to_string(),
        mode: "matched",
        params,
        tokenizer: "simple-v1",
        num_docs: docs.ids.len(),
        num_queries: queries.ids.len(),
        index_build_ms: median(&build_ms),
        index_build_runs_ms: build_ms,
        timed_passes: pass_total_ms.len(),
        pass_total_ms,
        overhead_us: median(&probe_us),
        notes,
    };
    let meta_file = File::create(args.out.with_extension("meta.json"))?;
    serde_json::to_writer_pretty(meta_file, &meta)?;
    Ok(())
}

fn main() -> ExitCode {
    let args = Args::parse();
    let fixed = (tantivy_engine::K1, tantivy_engine::B);
    if args.library == Library::Tantivy && (args.k1.unwrap_or(1.5), args.b.unwrap_or(0.75)) != fixed
    {
        eprintln!("error: tantivy fixes k1 = 1.2 and b = 0.75; pass --k1 1.2 --b 0.75");
        return ExitCode::from(2);
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
