//! `bm25` command-line tool. Arguments and outputs are defined in `docs/formats.md`, section 6.
//!
//! ```text
//! bm25 search   --corpus P --queries P --out P [--k 100] [--k1 1.5] [--b 0.75] [--epsilon 0.25]
//!               [--proximity ALPHA [--window 5] [--candidates 100]] [--system NAME]
//! bm25 query    --corpus P [--k 10] [--proximity ALPHA ...] query words...
//! bm25 tokenize --input P --out P
//! ```
//!
//! Exit codes: 0 success, 1 runtime error, 2 bad arguments.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use ferrum_ir_bm25::proximity::{DEFAULT_CANDIDATES, DEFAULT_WINDOW};
use ferrum_ir_bm25::run_file::{MetaParams, MetaProximity, RunHit, RunLine, RunMeta, TokenLine};
use ferrum_ir_bm25::{Bm25Error, Bm25Index, Bm25Params, Hit, ProximityParams, Variant};
use ferrum_ir_common::beir::{Document, load_corpus, load_queries, read_jsonl};
use ferrum_ir_common::tokenizer::{TOKENIZER_NAME, tokenize};

/// `Box<dyn Error>` means "any error type". Handy in a binary, where we only
/// print the error; libraries return precise types instead (see `ferrum_ir_common::Error`).
type AppResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

// clap reads these struct definitions and generates the argument parser,
// `--help` text and error messages. Doc comments become help text.

/// BM25 search over an inverted index.
#[derive(Parser)]
#[command(name = "bm25", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run every query in a file and write a run file plus metadata.
    Search(SearchArgs),
    /// Print the top results for one query.
    Query(QueryArgs),
    /// Write the tokens of every row in a JSONL file (tokenizer parity check).
    Tokenize(TokenizeArgs),
}

/// BM25 parameters, shared by `search` and `query`.
#[derive(Args)]
struct ParamArgs {
    /// Term-frequency saturation.
    #[arg(long, default_value_t = 1.5)]
    k1: f64,
    /// Document-length normalisation, between 0 and 1.
    #[arg(long, default_value_t = 0.75)]
    b: f64,
    /// Floor for negative IDFs, as a fraction of the average IDF (okapi only).
    #[arg(long, default_value_t = 0.25)]
    epsilon: f64,
    /// BM25 formula: okapi (rank_bm25) or lucene (Lucene, bm25s).
    #[arg(long, value_enum, default_value_t = VariantArg::Okapi)]
    variant: VariantArg,
}

/// Command-line mirror of `Variant`. clap's `ValueEnum` derive turns the
/// variants into the accepted values `okapi` and `lucene`.
#[derive(Clone, Copy, ValueEnum)]
enum VariantArg {
    Okapi,
    Lucene,
}

impl ParamArgs {
    fn to_params(&self) -> Bm25Params {
        Bm25Params {
            k1: self.k1,
            b: self.b,
            epsilon: self.epsilon,
            variant: match self.variant {
                VariantArg::Okapi => Variant::Okapi,
                VariantArg::Lucene => Variant::Lucene,
            },
        }
    }
}

/// The proximity twist, shared by `search` and `query`. Off unless `--proximity` is given.
#[derive(Args)]
struct ProximityArgs {
    /// Weight of the word-proximity bonus (enables the twist).
    #[arg(long, value_name = "ALPHA")]
    proximity: Option<f64>,
    /// Largest gap, in tokens, between two query words that earns a bonus.
    #[arg(long, default_value_t = DEFAULT_WINDOW, requires = "proximity")]
    window: u32,
    /// How many BM25 results are re-scored with the bonus.
    #[arg(long, default_value_t = DEFAULT_CANDIDATES, requires = "proximity")]
    candidates: usize,
}

impl ProximityArgs {
    /// `None` when the twist is off. `Option::map` runs the closure only for `Some`.
    fn to_params(&self) -> Option<ProximityParams> {
        self.proximity.map(|alpha| ProximityParams {
            alpha,
            window: self.window,
            candidates: self.candidates,
        })
    }

    fn validate(&self) -> Result<(), Bm25Error> {
        match self.to_params() {
            Some(params) => params.validate(),
            None => Ok(()),
        }
    }
}

#[derive(Args)]
struct SearchArgs {
    /// corpus.jsonl
    #[arg(long)]
    corpus: PathBuf,
    /// queries.<split>.jsonl
    #[arg(long)]
    queries: PathBuf,
    /// Run file to write; metadata goes to <name>.meta.json beside it.
    #[arg(long)]
    out: PathBuf,
    /// Number of hits to keep per query.
    #[arg(long, default_value_t = 100)]
    k: usize,
    /// System name written into the metadata [default: rust-bm25, or rust-bm25-proximity].
    #[arg(long)]
    system: Option<String>,
    #[command(flatten)]
    params: ParamArgs,
    #[command(flatten)]
    proximity: ProximityArgs,
}

#[derive(Args)]
struct QueryArgs {
    /// corpus.jsonl
    #[arg(long)]
    corpus: PathBuf,
    /// Number of hits to print.
    #[arg(long, default_value_t = 10)]
    k: usize,
    #[command(flatten)]
    params: ParamArgs,
    #[command(flatten)]
    proximity: ProximityArgs,
    /// Query text; quotes are optional.
    #[arg(required = true)]
    query: Vec<String>,
}

#[derive(Args)]
struct TokenizeArgs {
    /// corpus.jsonl or queries.<split>.jsonl
    #[arg(long)]
    input: PathBuf,
    /// JSONL file of {"id", "tokens"} to write.
    #[arg(long)]
    out: PathBuf,
}

fn main() -> ExitCode {
    // On bad arguments clap prints help and exits with code 2 by itself.
    let cli = Cli::parse();

    // Invalid BM25 or proximity parameters are also bad arguments: exit 2.
    let checked = match &cli.command {
        Command::Search(args) => Some((&args.params, &args.proximity)),
        Command::Query(args) => Some((&args.params, &args.proximity)),
        Command::Tokenize(_) => None,
    };
    if let Some((params, proximity)) = checked
        // `and_then` runs the second check only if the first passed.
        && let Err(err) = params
            .to_params()
            .validate()
            .and_then(|()| proximity.validate())
    {
        eprintln!("error: {err}");
        return ExitCode::from(2);
    }

    let result = match cli.command {
        Command::Search(args) => run_search(&args),
        Command::Query(args) => run_query(&args),
        Command::Tokenize(args) => run_tokenize(&args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_search(args: &SearchArgs) -> AppResult {
    let docs = load_corpus(&args.corpus)?;
    let queries = load_queries(&args.queries)?;
    eprintln!("loaded {} documents, {} queries", docs.len(), queries.len());

    let started = Instant::now();
    let index = build_index(&docs, args.params.to_params())?;
    let index_build_ms = started.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "indexed {} terms, {} positions in {index_build_ms:.1} ms",
        index.num_terms(),
        index.num_positions()
    );
    let proximity = args.proximity.to_params();

    let mut out = create_file(&args.out)?;
    for query in &queries {
        // Timed region = tokenize + score + top-k, the same as python/baseline.py.
        let started = Instant::now();
        let hits = search(&index, &tokenize(&query.text), args.k, proximity.as_ref());
        let latency_us = started.elapsed().as_secs_f64() * 1e6;

        let line = RunLine {
            query_id: query.id.clone(),
            latency_us,
            hits: hits
                .iter()
                .enumerate()
                .map(|(i, hit)| RunHit {
                    doc_id: docs[hit.doc as usize].id.clone(),
                    rank: i + 1,
                    score: hit.score,
                })
                .collect(),
        };
        serde_json::to_writer(&mut out, &line)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;

    let default_system = match proximity {
        Some(_) => "rust-bm25-proximity",
        None => "rust-bm25",
    };
    let meta = RunMeta {
        // `unwrap_or_else` uses the given name, or computes the default if none was given.
        system: args
            .system
            .clone()
            .unwrap_or_else(|| default_system.to_string()),
        tokenizer: TOKENIZER_NAME.to_string(),
        params: MetaParams {
            k1: args.params.k1,
            b: args.params.b,
            epsilon: args.params.epsilon,
            k: args.k,
            variant: args.params.to_params().variant.name().to_string(),
            proximity: proximity.map(|p| MetaProximity {
                alpha: p.alpha,
                window: p.window,
                candidates: p.candidates,
            }),
        },
        corpus: args.corpus.display().to_string(),
        queries: args.queries.display().to_string(),
        num_docs: docs.len(),
        num_queries: queries.len(),
        index_build_ms,
    };
    // "runs/rust-bm25.jsonl" → "runs/rust-bm25.meta.json"
    let meta_path = args.out.with_extension("meta.json");
    let mut meta_file = create_file(&meta_path)?;
    serde_json::to_writer_pretty(&mut meta_file, &meta)?;
    meta_file.write_all(b"\n")?;
    meta_file.flush()?;

    eprintln!("wrote {} and {}", args.out.display(), meta_path.display());
    Ok(())
}

fn run_query(args: &QueryArgs) -> AppResult {
    let docs = load_corpus(&args.corpus)?;
    let index = build_index(&docs, args.params.to_params())?;
    let query = args.query.join(" ");
    let proximity = args.proximity.to_params();
    let hits = search(&index, &tokenize(&query), args.k, proximity.as_ref());

    if hits.is_empty() {
        println!("no matches for {query:?}");
    }
    for (i, hit) in hits.iter().enumerate() {
        let doc = &docs[hit.doc as usize];
        // Take characters, not bytes: slicing a UTF-8 string mid-character would panic.
        let title: String = doc.title.chars().take(70).collect();
        println!("{:>3}  {:>8.4}  {:<10}  {title}", i + 1, hit.score, doc.id);
    }
    Ok(())
}

fn run_tokenize(args: &TokenizeArgs) -> AppResult {
    // Query rows have no title; `Document` defaults it to "", which tokenizes the same.
    let rows: Vec<Document> = read_jsonl(&args.input)?;
    let mut out = create_file(&args.out)?;
    for row in &rows {
        let line = TokenLine {
            id: &row.id,
            tokens: tokenize(&row.indexed_text()),
        };
        serde_json::to_writer(&mut out, &line)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    eprintln!(
        "wrote tokens for {} rows to {}",
        rows.len(),
        args.out.display()
    );
    Ok(())
}

/// Plain BM25, or BM25 plus the proximity bonus when `proximity` is `Some`.
///
/// `Option<&ProximityParams>` borrows the settings if there are any;
/// `Option::as_ref` at the call site turns `&Option<T>` into `Option<&T>`.
fn search(
    index: &Bm25Index,
    query: &[String],
    k: usize,
    proximity: Option<&ProximityParams>,
) -> Vec<Hit> {
    match proximity {
        Some(params) => index.search_with_proximity(query, k, params),
        None => index.search(query, k),
    }
}

/// Tokenizes every document and builds the index.
fn build_index(docs: &[Document], params: Bm25Params) -> AppResult<Bm25Index> {
    let tokenized: Vec<Vec<String>> = docs
        .iter()
        .map(|doc| tokenize(&doc.indexed_text()))
        .collect();
    Ok(Bm25Index::build(&tokenized, params)?)
}

/// Creates `path` (and its parent folders) for buffered writing.
fn create_file(path: &Path) -> AppResult<BufWriter<File>> {
    let io_error = |source| ferrum_ir_common::Error::Io {
        path: path.to_path_buf(),
        source,
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(io_error)?;
    }
    let file = File::create(path).map_err(io_error)?;
    Ok(BufWriter::new(file))
}
