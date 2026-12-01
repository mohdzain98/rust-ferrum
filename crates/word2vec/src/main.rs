//! `word2vec` command-line tool. Subcommands grow with the milestones in
//! `docs/projects/02-word2vec.md`: `vocab` and `train` so far.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use ferrum_ir_word2vec::train::sentences;
use ferrum_ir_word2vec::{TrainParams, Vocab, train};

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
    /// Train skip-gram vectors and print one line per epoch (saving comes in M5).
    Train {
        /// Corpus file: words separated by whitespace.
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value_t = 5)]
        min_count: u64,
        #[arg(long, default_value_t = 100)]
        dim: usize,
        #[arg(long, default_value_t = 5)]
        window: usize,
        /// Negative samples per pair.
        #[arg(long, default_value_t = 5)]
        negative: usize,
        #[arg(long, default_value_t = 1e-3)]
        sample: f64,
        #[arg(long, default_value_t = 5)]
        epochs: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Train on only the first N tokens (quick tests); 0 = all.
        #[arg(long, default_value_t = 0)]
        limit: usize,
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
        Command::Train {
            corpus,
            min_count,
            dim,
            window,
            negative,
            sample,
            epochs,
            seed,
            limit,
        } => {
            let text = std::fs::read_to_string(&corpus)
                .map_err(|e| format!("reading {}: {e}", corpus.display()))?;
            let mut tokens: Vec<&str> = text.split_whitespace().collect();
            if limit > 0 {
                tokens.truncate(limit);
            }
            let vocab = Vocab::build(tokens.iter().copied(), min_count);
            let (sents, raw) = sentences(&tokens, &vocab);
            let params = TrainParams {
                dim,
                window,
                negative,
                sample,
                epochs,
                seed,
                ..TrainParams::default()
            };
            eprintln!(
                "vocabulary {} words, {raw} raw tokens, {params:?}",
                vocab.len()
            );
            let started = std::time::Instant::now();
            train(&vocab, &sents, raw, &params, |s| {
                println!(
                    "epoch {} eval_loss {:.4} online_loss {:.4} (wrong-side skips {:.4}% of targets, {:.4} of the loss) pairs {} trained_words {} lr {:.5} seconds {:.1} words/s {:.0}",
                    s.epoch,
                    s.eval_loss.unwrap_or(f64::NAN),
                    s.mean_loss,
                    100.0 * s.wrong_skip_rate,
                    s.wrong_skip_loss,
                    s.pairs,
                    s.trained_words,
                    s.lr,
                    s.seconds,
                    raw as f64 / s.seconds
                );
            })
            .map_err(|e| e.to_string())?;
            println!("total seconds {:.1}", started.elapsed().as_secs_f64());
            Ok(())
        }
    }
}
