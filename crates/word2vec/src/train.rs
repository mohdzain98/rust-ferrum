//! The training loop: epochs over sentences, subsampling, pairs, learning rate.
//!
//! Settings default to gensim's skip-gram defaults with `negative=5`, so a run is
//! comparable with `gensim.models.Word2Vec(sg=1, workers=1)`.
//!
//! **Learning rate** (gensim's word-based decay): before each sentence,
//!
//! lr = alpha − (alpha − min_alpha) · (epoch + raw words done this epoch / raw words per epoch) / epochs
//!
//! "Raw words" counts every corpus token, including words outside the vocabulary
//! and words removed by subsampling, as gensim does.

use std::time::Instant;

use serde::Serialize;

use crate::model::{Model, StepLoss};
use crate::negative::NegativeTable;
use crate::pairs::{SENTENCE_LEN, for_each_pair, subsample};
use crate::rng::Rng;
use crate::vocab::Vocab;

/// Training settings. `Default` gives gensim's skip-gram defaults.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrainParams {
    pub dim: usize,
    pub window: usize,
    pub negative: usize,
    pub ns_exponent: f64,
    pub sample: f64,
    pub alpha: f32,
    pub min_alpha: f32,
    pub epochs: usize,
    pub seed: u64,
    /// Size of the fixed evaluation sample (pairs scored without updates after
    /// every epoch); 0 turns it off.
    pub eval_pairs: usize,
}

impl Default for TrainParams {
    fn default() -> Self {
        Self {
            dim: 100,
            window: 5,
            negative: 5,
            ns_exponent: 0.75,
            sample: 1e-3,
            alpha: 0.025,
            min_alpha: 0.0001,
            epochs: 5,
            seed: 1,
            eval_pairs: 100_000,
        }
    }
}

/// What happened in one epoch, reported through the `on_epoch` callback.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EpochStats {
    /// 1-based epoch number.
    pub epoch: usize,
    /// Words left after subsampling (center words trained).
    pub trained_words: u64,
    /// (center, context) pairs trained.
    pub pairs: u64,
    /// Mean loss per pair (positive + negatives), before each update.
    pub mean_loss: f64,
    /// Mean loss on the fixed evaluation sample after this epoch (`None` if off).
    /// Unlike `mean_loss`, the model is frozen while it is measured.
    pub eval_loss: Option<f64>,
    /// Fraction of scored targets skipped on the wrong side (see [`crate::model::StepLoss`]).
    pub wrong_skip_rate: f64,
    /// Their contribution to `mean_loss`.
    pub wrong_skip_loss: f64,
    /// Learning rate at the end of the epoch.
    pub lr: f32,
    /// Wall-clock seconds for the epoch.
    pub seconds: f64,
}

/// What the training loop needs from a model. Both [`Model`] (plain word2vec)
/// and [`crate::subword::SubwordModel`] (the n-gram twist) implement it, so one
/// loop trains either.
///
/// Python comparison: like an abstract base class or a `typing.Protocol` with
/// these methods. In Rust, `train_model<M: SkipGram>` is compiled once per model
/// type ("monomorphised"), so calling these methods costs no more than a direct call.
pub trait SkipGram {
    /// Vector length.
    fn dim(&self) -> usize;
    /// One SGD step; see [`Model::train_pair`].
    fn train_pair(
        &mut self,
        center: u32,
        context: u32,
        negatives: &[u32],
        lr: f32,
        scratch: &mut [f32],
    ) -> StepLoss;
    /// Loss of one pair without updating (for the frozen evaluation sample).
    fn pair_loss(&self, center: u32, context: u32, negatives: &[u32]) -> f64;
    /// Length of the scratch buffer `train_pair` needs. A *default method*: types
    /// get this body unless they write their own.
    fn scratch_len(&self) -> usize {
        self.dim()
    }
}

/// XORed into the seed so the evaluation sample has its own random stream.
const EVAL_SEED_MIX: u64 = 0x5EED_E7A1;

/// A fixed set of (center, context, negatives), drawn once before training.
///
/// Pairs come from the training text with subsampling off and the full window,
/// so this is a training-set loss of the *whole* model, not a held-out score.
struct EvalSample {
    pairs: Vec<(u32, u32)>,
    /// `negative` ids per pair, stored flat: pair i uses `negatives[i*k..(i+1)*k]`.
    negatives: Vec<u32>,
    k: usize,
}

impl EvalSample {
    fn draw(
        sentences: &[Vec<u32>],
        table: &NegativeTable,
        params: &TrainParams,
        rng: &mut Rng,
    ) -> Option<Self> {
        let usable: Vec<&Vec<u32>> = sentences.iter().filter(|s| s.len() >= 2).collect();
        if params.eval_pairs == 0 || usable.is_empty() {
            return None;
        }
        let k = params.negative;
        let mut pairs = Vec::with_capacity(params.eval_pairs);
        let mut negatives = Vec::with_capacity(params.eval_pairs * k);
        while pairs.len() < params.eval_pairs {
            let s = usable[rng.below(usable.len() as u64) as usize];
            let pos = rng.below(s.len() as u64) as usize;
            // Offset in [-window, window] \ {0}, clipped to the sentence.
            let offset = rng.below(2 * params.window as u64) as isize - params.window as isize;
            let offset = if offset >= 0 { offset + 1 } else { offset };
            // `checked_add_signed`: usize + isize, `None` if it would go below 0.
            let Some(ctx) = pos.checked_add_signed(offset).filter(|&c| c < s.len()) else {
                continue;
            };
            pairs.push((s[pos], s[ctx]));
            negatives.extend((0..k).map(|_| table.sample(rng)));
        }
        Some(Self {
            pairs,
            negatives,
            k,
        })
    }

    fn mean_loss(&self, model: &impl SkipGram) -> f64 {
        let total: f64 = self
            .pairs
            .iter()
            .enumerate()
            .map(|(i, &(c, x))| {
                model.pair_loss(c, x, &self.negatives[i * self.k..(i + 1) * self.k])
            })
            .sum();
        total / self.pairs.len() as f64
    }
}

/// Running sums of [`StepLoss`] over an epoch (u64: billions of targets).
#[derive(Default)]
struct StepTotals {
    loss: f64,
    targets: u64,
    wrong_skips: u64,
    wrong_skip_loss: f64,
}

impl StepTotals {
    fn add(&mut self, step: StepLoss) {
        self.loss += step.loss;
        self.targets += u64::from(step.targets);
        self.wrong_skips += u64::from(step.wrong_skips);
        self.wrong_skip_loss += step.wrong_skip_loss;
    }
}

/// Errors that stop training before it starts.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainError {
    /// No word reached `min_count`.
    EmptyVocabulary,
    /// A setting is out of range; the text says which.
    BadParam(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyVocabulary => write!(f, "no word reached min_count; nothing to train"),
            Self::BadParam(what) => write!(f, "invalid setting: {what}"),
        }
    }
}

impl std::error::Error for TrainError {}

/// Split raw tokens into gensim-style sentences of `SENTENCE_LEN` raw words,
/// then keep only vocabulary words. Returns (sentences of ids, raw word count).
pub fn sentences(tokens: &[&str], vocab: &Vocab) -> (Vec<Vec<u32>>, u64) {
    let sentences = tokens
        .chunks(SENTENCE_LEN)
        .map(|chunk| vocab.encode(chunk.iter().copied()))
        .collect();
    (sentences, tokens.len() as u64)
}

fn check_params(params: &TrainParams) -> Result<(), TrainError> {
    if params.dim == 0 || params.window == 0 || params.epochs == 0 {
        return Err(TrainError::BadParam(
            "dim, window and epochs must be > 0".into(),
        ));
    }
    Ok(())
}

/// Train plain word2vec. `sentences` come from [`sentences`]; `raw_words` is the
/// total raw token count per epoch. `on_epoch` is called after every epoch.
pub fn train(
    vocab: &Vocab,
    sentences: &[Vec<u32>],
    raw_words: u64,
    params: &TrainParams,
    on_epoch: impl FnMut(&EpochStats),
) -> Result<Model, TrainError> {
    check_params(params)?;
    let mut rng = Rng::new(params.seed);
    let model = Model::new(vocab.len(), params.dim, &mut rng);
    train_model(model, rng, vocab, sentences, raw_words, params, on_epoch)
}

/// Train any [`SkipGram`] model that has already been initialised. `rng` continues
/// the random stream used to initialise it, so a seed gives one fixed run.
pub fn train_model<M: SkipGram>(
    mut model: M,
    mut rng: Rng,
    vocab: &Vocab,
    sentences: &[Vec<u32>],
    raw_words: u64,
    params: &TrainParams,
    mut on_epoch: impl FnMut(&EpochStats),
) -> Result<M, TrainError> {
    check_params(params)?;
    // `?` on an Option-turned-Result: return early with this error if `None`.
    let table = NegativeTable::new(vocab, params.ns_exponent).ok_or(TrainError::EmptyVocabulary)?;
    let keep = vocab.keep_probabilities(params.sample);
    let eval = EvalSample::draw(
        sentences,
        &table,
        params,
        &mut Rng::new(params.seed ^ EVAL_SEED_MIX),
    );
    // Scratch buffers reused for every pair (no allocation in the hot loop).
    let mut work = vec![0.0_f32; model.scratch_len()];
    let mut negatives = vec![0_u32; params.negative];

    // Raw length of each sentence: every chunk is SENTENCE_LEN except maybe the last.
    let raw_len = |i: usize| -> u64 {
        let start = (i * SENTENCE_LEN) as u64;
        (raw_words - start).min(SENTENCE_LEN as u64)
    };
    let span = params.alpha - params.min_alpha;

    for epoch in 0..params.epochs {
        let started = Instant::now();
        let (mut done_raw, mut trained_words, mut pairs) = (0_u64, 0_u64, 0_u64);
        let mut totals = StepTotals::default();
        let mut lr = params.alpha;

        for (i, sentence) in sentences.iter().enumerate() {
            let progress =
                (epoch as f64 + done_raw as f64 / raw_words as f64) / params.epochs as f64;
            lr = (params.alpha - span * progress as f32).max(params.min_alpha);

            let kept = subsample(sentence, &keep, &mut rng);
            trained_words += kept.len() as u64;
            // The closure needs the RNG too, but `for_each_pair` already holds
            // `&mut rng` for window draws. Two mutable borrows of one value at once
            // are not allowed, so negatives come from a second stream, seeded from
            // the first: deterministic, and the borrow checker is satisfied.
            let mut neg_rng = Rng::new(rng.next_u64());
            for_each_pair(&kept, params.window, &mut rng, |center, context| {
                for slot in negatives.iter_mut() {
                    *slot = table.sample(&mut neg_rng);
                }
                totals.add(model.train_pair(center, context, &negatives, lr, &mut work));
                pairs += 1;
            });
            done_raw += raw_len(i);
        }

        on_epoch(&EpochStats {
            epoch: epoch + 1,
            trained_words,
            pairs,
            mean_loss: totals.loss / pairs.max(1) as f64,
            wrong_skip_rate: totals.wrong_skips as f64 / totals.targets.max(1) as f64,
            wrong_skip_loss: totals.wrong_skip_loss / pairs.max(1) as f64,
            lr,
            seconds: started.elapsed().as_secs_f64(),
            eval_loss: eval.as_ref().map(|e| e.mean_loss(&model)),
        });
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOPIC_A: [&str; 5] = ["cat", "dog", "pet", "fur", "paw"];
    const TOPIC_B: [&str; 5] = ["car", "road", "wheel", "fuel", "engine"];

    /// Two "topics": 2,000 words of A, then 2,000 of B, so they meet only once.
    /// (Alternating short blocks would make the last word of B a neighbour of the
    /// first word of A every time, and the model would rightly learn that.)
    fn toy_corpus() -> Vec<&'static str> {
        let mut text = Vec::new();
        for topic in [TOPIC_A, TOPIC_B] {
            for _ in 0..400 {
                text.extend(topic);
            }
        }
        text
    }

    fn small_params() -> TrainParams {
        TrainParams {
            dim: 10,
            window: 2,
            sample: 0.0,
            epochs: 20,
            eval_pairs: 10_000,
            ..TrainParams::default()
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let n = |x: &[f32]| crate::model::dot(x, x).sqrt();
        crate::model::dot(a, b) / (n(a) * n(b))
    }

    #[test]
    fn loss_falls_and_topics_separate() {
        let tokens = toy_corpus();
        let vocab = Vocab::build(tokens.iter().copied(), 1);
        let (sents, raw) = sentences(&tokens, &vocab);
        let mut losses = Vec::new();
        let model = train(&vocab, &sents, raw, &small_params(), |s| {
            losses.push(s.eval_loss.expect("evaluation sample is on"))
        })
        .expect("trains");
        // The frozen-model loss drops sharply (4.09 → about 1.8 here), then only wobbles:
        // this tiny repetitive corpus is learned within two epochs.
        let (first, last) = (losses[0], losses[losses.len() - 1]);
        assert!(last < 0.5 * first, "{losses:?}");

        let v = |w: &str| model.vector(vocab.id(w).expect("in vocab"));
        // Mean cosine over word pairs within a topic, and across the two topics.
        let mean = |pairs: Vec<(&str, &str)>| {
            let n = pairs.len() as f32;
            pairs.iter().map(|&(a, b)| cosine(v(a), v(b))).sum::<f32>() / n
        };
        let mut within = Vec::new();
        for topic in [TOPIC_A, TOPIC_B] {
            for (i, &a) in topic.iter().enumerate() {
                for &b in &topic[i + 1..] {
                    within.push((a, b));
                }
            }
        }
        let across = TOPIC_A
            .iter()
            .flat_map(|&a| TOPIC_B.iter().map(move |&b| (a, b)))
            .collect();
        let (same, other) = (mean(within), mean(across));
        assert!(same > other, "same topic {same} vs other {other}");
    }

    #[test]
    fn same_seed_same_vectors() {
        let tokens = toy_corpus();
        let vocab = Vocab::build(tokens.iter().copied(), 1);
        let (sents, raw) = sentences(&tokens, &vocab);
        let p = TrainParams {
            epochs: 2,
            ..small_params()
        };
        let a = train(&vocab, &sents, raw, &p, |_| {}).expect("trains");
        let b = train(&vocab, &sents, raw, &p, |_| {}).expect("trains");
        assert_eq!(a.input_matrix(), b.input_matrix());
    }

    #[test]
    fn learning_rate_reaches_min_alpha_at_the_end() {
        let tokens = toy_corpus();
        let vocab = Vocab::build(tokens.iter().copied(), 1);
        let (sents, raw) = sentences(&tokens, &vocab);
        let mut last_lr = 0.0;
        let p = TrainParams {
            epochs: 3,
            ..small_params()
        };
        train(&vocab, &sents, raw, &p, |s| last_lr = s.lr).expect("trains");
        // One sentence here (4,000 words < 10,000), so the last lr is set at the
        // start of epoch 3: progress 2/3.
        let expected = 0.025 - (0.025 - 0.0001) * 2.0 / 3.0;
        assert!((last_lr - expected).abs() < 1e-6, "{last_lr}");
    }

    #[test]
    fn rejects_empty_vocabulary_and_bad_params() {
        let vocab = Vocab::build("a b".split_whitespace(), 5);
        let err = train(&vocab, &[], 2, &TrainParams::default(), |_| {});
        assert_eq!(err.unwrap_err(), TrainError::EmptyVocabulary);
        let vocab = Vocab::build("a a".split_whitespace(), 1);
        let p = TrainParams {
            dim: 0,
            ..TrainParams::default()
        };
        assert!(matches!(
            train(&vocab, &[], 2, &p, |_| {}),
            Err(TrainError::BadParam(_))
        ));
    }
}
