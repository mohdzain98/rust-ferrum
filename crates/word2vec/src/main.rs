//! `word2vec` command-line tool. Subcommands grow with the milestones in
//! `docs/projects/02-word2vec.md`; for now only `vocab`.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ferrum_ir_word2vec::Vocab;

#[derive(Parser)]
#[command(about = "Skip-gram word2vec with negative sampling")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build the vocabulary and print its size and most frequent words.
    Vocab {
        /// Corpus file: words separated by whitespace (e.g. data/word2vec/text8.txt).
        #[arg(long)]
        corpus: PathBuf,
        /// Words seen fewer times than this get no vector.
        #[arg(long, default_value_t = 5)]
        min_count: u64,
        /// Subsampling threshold; 0 turns it off.
        #[arg(long, default_value_t = 1e-3)]
        sample: f64,
        /// How many of the most frequent words to print.
        #[arg(long, default_value_t = 10)]
        top: usize,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Vocab {
            corpus,
            min_count,
            sample,
            top,
        } => {
            // text8 is 100 MB: reading it whole is simpler than streaming, and fits in memory.
            let text = std::fs::read_to_string(&corpus)
                .map_err(|e| format!("reading {}: {e}", corpus.display()))?;
            let vocab = Vocab::build(text.split_whitespace(), min_count);
            let keep = vocab.keep_probabilities(sample);
            // Expected number of tokens left after subsampling: Σ count × keep.
            let kept: f64 = (0..vocab.len())
                .map(|i| vocab.count(i as u32) as f64 * keep[i])
                .sum();
            println!("words in vocabulary: {}", vocab.len());
            println!("tokens covered:      {}", vocab.total());
            println!(
                "expected after subsampling: {kept:.0} ({:.1}%)",
                100.0 * kept / vocab.total() as f64
            );
            for id in 0..top.min(vocab.len()) as u32 {
                println!(
                    "{:>3} {:<10} count {:>9}  keep {:.4}",
                    id,
                    vocab.word(id),
                    vocab.count(id),
                    keep[id as usize]
                );
            }
            Ok(())
        }
    }
}
