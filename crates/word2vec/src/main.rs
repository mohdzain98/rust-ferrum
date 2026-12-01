//! `word2vec` command-line tool (milestones in `docs/projects/02-word2vec.md`).
//!
//! - `vocab`: vocabulary size and the most frequent words.
//! - `train`: train vectors (plain, or with `--subwords` n-grams); with `--out`,
//!   save them plus `<out>.meta.json`.
//! - `vectors`: vectors from a saved model (`train --save-model`), incl. new words.
//! - `neighbors`: nearest words, or an analogy, from a saved vector file.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use ferrum_ir_word2vec::model_file;
use ferrum_ir_word2vec::train::sentences;
use ferrum_ir_word2vec::{
    Embeddings, EpochStats, Rng, SavedModel, SubwordModel, SubwordParams, TrainParams, Vocab,
    train, train_model,
};
use serde::Serialize;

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
    /// Train skip-gram vectors, printing one line per epoch.
    Train {
        /// Corpus file: words separated by whitespace.
        #[arg(long)]
        corpus: PathBuf,
        /// Where to save the vectors (word2vec text format). Also writes `<out>.meta.json`.
        #[arg(long)]
        out: Option<PathBuf>,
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
        /// Pairs in the fixed evaluation sample; 0 turns it off.
        #[arg(long, default_value_t = 100_000)]
        eval_pairs: usize,
        /// Train on only the first N tokens (quick tests); 0 = all.
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Use character n-grams (the fastText twist) instead of plain word vectors.
        #[arg(long)]
        subwords: bool,
        /// Shortest n-gram, in characters (with --subwords).
        #[arg(long, default_value_t = 3)]
        min_n: usize,
        /// Longest n-gram, in characters (with --subwords).
        #[arg(long, default_value_t = 6)]
        max_n: usize,
        /// Hash buckets for n-grams (with --subwords).
        #[arg(long, default_value_t = 2_000_000)]
        buckets: u32,
        /// File of extra words (one per line) to save vectors for, built from their
        /// n-grams, if they are not in the vocabulary. Needs --subwords.
        #[arg(long, requires = "subwords")]
        extra_words: Option<PathBuf>,
        /// Also save the whole model (binary, `docs/formats.md` §8), so vectors for
        /// new words can be made later with `vectors --model`.
        #[arg(long)]
        save_model: Option<PathBuf>,
    },
    /// Write vectors from a saved model: the vocabulary, plus n-gram vectors for
    /// listed words outside it (subword models only).
    Vectors {
        /// Model file written by `train --save-model`.
        #[arg(long)]
        model: PathBuf,
        /// Extra words, one per line.
        #[arg(long)]
        words: Option<PathBuf>,
        /// Output vector file (word2vec text format).
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the nearest words to `--word`, or answer `--analogy a b c` (a : b :: c : ?).
    Neighbors {
        /// Vector file in word2vec text format.
        #[arg(long)]
        vectors: PathBuf,
        /// One or more words, each answered separately.
        #[arg(long, num_args = 1.., required_unless_present = "analogy")]
        word: Vec<String>,
        #[arg(long, num_args = 3, value_names = ["A", "B", "C"])]
        analogy: Option<Vec<String>>,
        #[arg(long, default_value_t = 10)]
        k: usize,
    },
}

/// Written next to the vectors as `<out>.meta.json` (`docs/formats.md` §8).
#[derive(Serialize)]
struct TrainMeta<'a> {
    system: &'static str,
    version: &'static str,
    corpus: &'a Path,
    params: &'a TrainParams,
    /// n-gram settings, or null for plain word2vec.
    subwords: Option<SubwordParams>,
    /// Words saved after the vocabulary, with vectors built from n-grams only.
    extra_words: usize,
    min_count: u64,
    threads: u32,
    vocab_size: usize,
    raw_words: u64,
    /// Reading the corpus file into memory.
    read_seconds: f64,
    /// Counting words, building the vocabulary and encoding sentences.
    vocab_seconds: f64,
    /// All epochs, including the evaluation-sample scoring.
    train_seconds: f64,
    epochs: &'a [EpochStats],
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

fn read_corpus(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))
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
            let text = read_corpus(&corpus)?;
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
            out,
            min_count,
            dim,
            window,
            negative,
            sample,
            epochs,
            seed,
            eval_pairs,
            limit,
            subwords,
            min_n,
            max_n,
            buckets,
            extra_words,
            save_model,
        } => {
            let t0 = Instant::now();
            let text = read_corpus(&corpus)?;
            let read_seconds = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let mut tokens: Vec<&str> = text.split_whitespace().collect();
            if limit > 0 {
                tokens.truncate(limit);
            }
            let vocab = Vocab::build(tokens.iter().copied(), min_count);
            let (sents, raw) = sentences(&tokens, &vocab);
            let vocab_seconds = t1.elapsed().as_secs_f64();

            let params = TrainParams {
                dim,
                window,
                negative,
                sample,
                epochs,
                seed,
                eval_pairs,
                ..TrainParams::default()
            };
            eprintln!(
                "vocabulary {} words, {raw} raw tokens, {params:?}",
                vocab.len()
            );
            let mut log = Vec::new();
            // Defined once, used by whichever model trains. `&mut on_epoch` can be
            // passed where `impl FnMut` is expected, because `&mut F` is itself FnMut.
            let mut on_epoch = |s: &EpochStats| {
                println!(
                    "epoch {} eval_loss {:.4} online_loss {:.4} (wrong-side skips {:.4}% of targets) lr {:.5} seconds {:.1} words/s {:.0}",
                    s.epoch,
                    s.eval_loss.unwrap_or(f64::NAN),
                    s.mean_loss,
                    100.0 * s.wrong_skip_rate,
                    s.lr,
                    s.seconds,
                    raw as f64 / s.seconds
                );
                log.push(s.clone());
            };
            let subword_params = subwords.then_some(SubwordParams {
                min_n,
                max_n,
                buckets,
            });
            let t2 = Instant::now();
            // Both branches produce the same shape: words and a flat matrix.
            let (mut words, mut matrix, model) = match subword_params {
                None => {
                    let m = train(&vocab, &sents, raw, &params, &mut on_epoch)
                        .map_err(|e| e.to_string())?;
                    let matrix = m.input_matrix().to_vec();
                    (vocab.words().to_vec(), matrix, SavedModel::Plain(m))
                }
                Some(sp) => {
                    if sp.min_n == 0 || sp.min_n > sp.max_n || sp.buckets == 0 {
                        return Err("need 0 < min_n <= max_n and buckets > 0".into());
                    }
                    let mut rng = Rng::new(seed);
                    let m = SubwordModel::new(&vocab, dim, sp, &mut rng);
                    let m = train_model(m, rng, &vocab, &sents, raw, &params, &mut on_epoch)
                        .map_err(|e| e.to_string())?;
                    (
                        vocab.words().to_vec(),
                        m.vocab_matrix(),
                        SavedModel::Subword(m),
                    )
                }
            };
            let train_seconds = t2.elapsed().as_secs_f64();
            println!("train seconds {train_seconds:.1}");

            // Unseen words: vectors from their n-grams, appended after the vocabulary.
            let mut extra_count = 0;
            if let (Some(path), SavedModel::Subword(m)) = (&extra_words, &model) {
                extra_count = append_unseen(&mut words, &mut matrix, m, &read_corpus(path)?);
            }

            if let Some(path) = &save_model {
                model_file::save(path, &vocab, &model)
                    .map_err(|e| format!("writing {}: {e}", path.display()))?;
                eprintln!("wrote model {}", path.display());
            }

            if let Some(out) = out {
                let embeddings = Embeddings::new(words, dim, matrix)
                    .ok_or("word list and matrix sizes differ")?;
                embeddings
                    .save(&out)
                    .map_err(|e| format!("writing {}: {e}", out.display()))?;
                let meta = TrainMeta {
                    system: "ferrum-ir-word2vec",
                    version: env!("CARGO_PKG_VERSION"),
                    corpus: &corpus,
                    params: &params,
                    subwords: subword_params,
                    extra_words: extra_count,
                    min_count,
                    threads: 1,
                    vocab_size: vocab.len(),
                    raw_words: raw,
                    read_seconds,
                    vocab_seconds,
                    train_seconds,
                    epochs: &log,
                };
                let meta_path = meta_path(&out);
                let json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
                std::fs::write(&meta_path, json + "\n")
                    .map_err(|e| format!("writing {}: {e}", meta_path.display()))?;
                eprintln!("wrote {} and {}", out.display(), meta_path.display());
            }
            Ok(())
        }
        Command::Vectors { model, words, out } => {
            let (vocab, saved) = model_file::load(&model)
                .map_err(|e| format!("reading {}: {e}", model.display()))?;
            let mut names = vocab.words().to_vec();
            let (dim, mut matrix) = match &saved {
                SavedModel::Plain(m) => (m.dim(), m.input_matrix().to_vec()),
                SavedModel::Subword(m) => (m.dim(), m.vocab_matrix()),
            };
            let mut added = 0;
            if let Some(path) = &words {
                let list = read_corpus(path)?;
                match &saved {
                    SavedModel::Subword(m) => {
                        added = append_unseen(&mut names, &mut matrix, m, &list)
                    }
                    SavedModel::Plain(_) => eprintln!(
                        "plain model: words outside the vocabulary get no vector (use --subwords)"
                    ),
                }
            }
            let embeddings =
                Embeddings::new(names, dim, matrix).ok_or("word list and matrix sizes differ")?;
            embeddings
                .save(&out)
                .map_err(|e| format!("writing {}: {e}", out.display()))?;
            eprintln!(
                "wrote {}: {} vocabulary words + {added} unseen",
                out.display(),
                vocab.len()
            );
            Ok(())
        }
        Command::Neighbors {
            vectors,
            word,
            analogy,
            k,
        } => {
            let embeddings = Embeddings::load(&vectors)
                .map_err(|e| format!("reading {}: {e}", vectors.display()))?;
            let print = |title: String, found: Option<Vec<ferrum_ir_word2vec::Neighbor>>| {
                println!("{title}");
                match found {
                    Some(list) => list
                        .iter()
                        .for_each(|n| println!("  {:<16} {:.4}", n.word, n.similarity)),
                    None => println!("  (not in vocabulary)"),
                }
            };
            if let Some([a, b, c]) = analogy.as_deref() {
                print(
                    format!("{a} : {b} :: {c} : ?"),
                    embeddings.analogy(a, b, c, k),
                );
            }
            for w in &word {
                print(w.clone(), embeddings.nearest(w, k));
            }
            Ok(())
        }
    }
}

/// Append n-gram vectors for the words in `list` (one per line) that are not
/// already in `words`; returns how many were added.
fn append_unseen(
    words: &mut Vec<String>,
    matrix: &mut Vec<f32>,
    model: &SubwordModel,
    list: &str,
) -> usize {
    let mut seen: std::collections::HashSet<String> = words.iter().cloned().collect();
    let mut added = 0;
    for w in list.lines().map(str::trim).filter(|w| !w.is_empty()) {
        // `insert` returns false if the word was already there: skips vocabulary
        // words and repeats in one step.
        if seen.insert(w.to_owned()) {
            matrix.extend(model.unseen_vector(w));
            words.push(w.to_owned());
            added += 1;
        }
    }
    added
}

/// `vectors.txt` → `vectors.txt.meta.json`.
fn meta_path(out: &Path) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    name.push(".meta.json");
    PathBuf::from(name)
}
