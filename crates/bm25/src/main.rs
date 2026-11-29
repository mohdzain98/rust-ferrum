//! `bm25` command-line tool. Arguments and outputs are defined in `docs/formats.md`, section 6.
//!
//! ```text
//! bm25 search   --corpus P --queries P --out P [--k 100] [--k1 1.5] [--b 0.75] [--epsilon 0.25]
//! bm25 query    --corpus P [--k 10] query words...
//! bm25 tokenize --input P --out P
//! ```
//!
//! Exit codes: 0 success, 1 runtime error, 2 bad arguments.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use ferrum_ir_bm25::run_file::{MetaParams, RunHit, RunLine, RunMeta, TokenLine};
use ferrum_ir_bm25::{Bm25Index, Bm25Params};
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
    /// Floor for negative IDFs, as a fraction of the average IDF.
    #[arg(long, default_value_t = 0.25)]
    epsilon: f64,
}

impl ParamArgs {
    fn to_params(&self) -> Bm25Params {
        Bm25Params {
            k1: self.k1,
            b: self.b,
            epsilon: self.epsilon,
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
    /// System name written into the metadata.
    #[arg(long, default_value = "rust-bm25")]
    system: String,
    #[command(flatten)]
    params: ParamArgs,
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

    // Invalid BM25 parameters are also bad arguments: exit 2.
    let params = match &cli.command {
        Command::Search(args) => Some(&args.params),
        Command::Query(args) => Some(&args.params),
        Command::Tokenize(_) => None,
    };
    if let Some(params) = params
        && let Err(err) = params.to_params().validate()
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
        "indexed {} terms in {index_build_ms:.1} ms",
        index.num_terms()
    );

    let mut out = create_file(&args.out)?;
    for query in &queries {
        // Timed region = tokenize + score + top-k, the same as python/baseline.py.
        let started = Instant::now();
        let hits = index.search(&tokenize(&query.text), args.k);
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

    let meta = RunMeta {
        system: args.system.clone(),
        tokenizer: TOKENIZER_NAME.to_string(),
        params: MetaParams {
            k1: args.params.k1,
            b: args.params.b,
            epsilon: args.params.epsilon,
            k: args.k,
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
    let hits = index.search(&tokenize(&query), args.k);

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
