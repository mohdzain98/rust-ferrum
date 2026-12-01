//! The twist: character n-grams, so unseen words still get vectors (the fastText idea).
//!
//! A word is wrapped as `<word>`, and every run of 3 to 6 characters is an n-gram:
//! `<where>` gives `<wh`, `whe`, `her`, `ere`, `re>`, `<whe`, … and `<where>` itself.
//! Each n-gram is hashed into one of `buckets` rows (2 million by default), so the
//! table does not grow with the number of distinct n-grams. Different n-grams can
//! share a row (a hash collision); with 2M rows that is rare enough to accept.
//!
//! **The word's input vector** is the average of its own row and its n-gram rows:
//!
//!   h(w) = (v_w + Σ_g z_g) / (1 + number of n-grams)
//!
//! Training is skip-gram with negative sampling, exactly as in [`crate::model`],
//! with `h(w)` in place of `v_w`. The gradient for `h(w)` is then added **in full**
//! to the word's row and to every n-gram row (fastText and gensim both do this,
//! rather than dividing it among them).
//!
//! **An unseen word** has no row of its own, but it has n-grams: its vector is the
//! average of their rows. `rarely` and `unreadable` share n-grams with seen words.
//!
//! Prior work: Bojanowski et al. 2017; gensim `FastText`. Differences from gensim:
//! - gensim divides the training sum by the number of n-grams only (not + 1);
//!   ours and original fastText divide by n-grams + 1;
//! - the hash is FNV-1a on UTF-8 bytes. gensim (following fastText) treats bytes
//!   as signed, which changes hashes of non-ASCII n-grams. text8 is ASCII, so
//!   this only matters for collisions, never for which n-grams exist.

use crate::model::{MAX_EXP, StepLoss, add_scaled, dot, sigmoid, softplus};
use crate::rng::Rng;
use crate::train::SkipGram;
use crate::vocab::Vocab;

/// n-gram settings: lengths `min_n..=max_n`, hashed into `buckets` rows.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct SubwordParams {
    pub min_n: usize,
    pub max_n: usize,
    pub buckets: u32,
}

impl Default for SubwordParams {
    /// fastText and gensim defaults.
    fn default() -> Self {
        Self {
            min_n: 3,
            max_n: 6,
            buckets: 2_000_000,
        }
    }
}

/// 32-bit FNV-1a hash: for each byte, XOR it in, then multiply by a fixed prime.
pub fn fnv1a(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 2_166_136_261;
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16_777_619);
    }
    hash
}

/// The character n-grams of `<word>`, lengths `min_n..=max_n`, as string slices.
///
/// Lengths count *characters*, not bytes. We first record where every character
/// starts (`char_indices`), then slice between those positions. Slicing a `str`
/// in the middle of a multi-byte character would panic, so byte offsets from
/// `char_indices` are the safe way to cut it.
pub fn char_ngrams(extended: &str, min_n: usize, max_n: usize) -> Vec<&str> {
    // Byte offset of each character, plus the end of the string.
    let bounds: Vec<usize> = extended
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(extended.len()))
        .collect();
    let chars = bounds.len() - 1;
    let mut out = Vec::new();
    for n in min_n..=max_n.min(chars) {
        for start in 0..=chars - n {
            out.push(&extended[bounds[start]..bounds[start + n]]);
        }
    }
    out
}

/// Bucket rows of a word's n-grams (with `<` and `>` added), in order.
pub fn ngram_buckets(word: &str, params: &SubwordParams) -> Vec<u32> {
    let extended = format!("<{word}>");
    char_ngrams(&extended, params.min_n, params.max_n)
        .into_iter()
        .map(|g| fnv1a(g.as_bytes()) % params.buckets)
        .collect()
}

/// Word rows, bucket rows and output vectors; each word's input rows precomputed.
///
/// The input matrix stacks `vocab_len` word rows, then `buckets` n-gram rows.
/// Which rows make up word `w` is stored as one flat list plus offsets (a
/// "compressed sparse row" layout): rows of `w` are `rows[offsets[w]..offsets[w+1]]`.
/// One allocation instead of 71K small `Vec`s.
#[derive(Debug, Clone)]
pub struct SubwordModel {
    dim: usize,
    vocab_len: usize,
    params: SubwordParams,
    input: Vec<f32>,
    output: Vec<f32>,
    offsets: Vec<usize>,
    rows: Vec<u32>,
}

impl SubwordModel {
    /// Input rows uniform in [-1/dim, 1/dim) (fastText); output rows zero.
    pub fn new(vocab: &Vocab, dim: usize, params: SubwordParams, rng: &mut Rng) -> Self {
        let vocab_len = vocab.len();
        let total_rows = vocab_len + params.buckets as usize;
        let scale = 2.0 / dim as f32;
        let input = (0..total_rows * dim)
            .map(|_| (rng.next_f32() - 0.5) * scale)
            .collect();

        let (offsets, rows) = Self::subword_rows(vocab, &params);
        Self {
            dim,
            vocab_len,
            params,
            input,
            output: vec![0.0; vocab_len * dim],
            offsets,
            rows,
        }
    }

    /// For each vocabulary word: its own row, then its n-gram bucket rows (CSR layout).
    fn subword_rows(vocab: &Vocab, params: &SubwordParams) -> (Vec<usize>, Vec<u32>) {
        let first_bucket = vocab.len() as u32;
        let mut offsets = Vec::with_capacity(vocab.len() + 1);
        let mut rows = Vec::new();
        offsets.push(0);
        for (id, word) in vocab.words().iter().enumerate() {
            rows.push(id as u32); // the word's own row first
            rows.extend(
                ngram_buckets(word, params)
                    .into_iter()
                    .map(|b| first_bucket + b),
            );
            offsets.push(rows.len());
        }
        (offsets, rows)
    }

    /// Rebuild a trained model from saved matrices (see `model_file`). `None` if the
    /// matrix sizes do not match the vocabulary, `dim` and `buckets`.
    pub fn from_parts(
        vocab: &Vocab,
        dim: usize,
        params: SubwordParams,
        input: Vec<f32>,
        output: Vec<f32>,
    ) -> Option<Self> {
        let vocab_len = vocab.len();
        let ok = dim > 0
            && input.len() == (vocab_len + params.buckets as usize) * dim
            && output.len() == vocab_len * dim;
        if !ok {
            return None;
        }
        let (offsets, rows) = Self::subword_rows(vocab, &params);
        Some(Self {
            dim,
            vocab_len,
            params,
            input,
            output,
            offsets,
            rows,
        })
    }

    /// Vector length. An inherent method with the same name as `SkipGram::dim`:
    /// `m.dim()` calls this one, so callers need not import the trait.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Word rows then bucket rows, row-major (for saving).
    pub fn input_matrix(&self) -> &[f32] {
        &self.input
    }

    /// Output vectors, row-major (for saving).
    pub fn output_matrix(&self) -> &[f32] {
        &self.output
    }

    pub fn params(&self) -> SubwordParams {
        self.params
    }

    /// Input rows (word row + n-gram rows) of vocabulary word `id`.
    fn word_rows(&self, id: u32) -> &[u32] {
        let i = id as usize;
        &self.rows[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Average of the given input rows, written into `out`.
    fn average_into(input: &[f32], dim: usize, rows: &[u32], out: &mut [f32]) {
        out.fill(0.0);
        for &r in rows {
            let r = r as usize;
            add_scaled(out, 1.0, &input[r * dim..(r + 1) * dim]);
        }
        let n = rows.len().max(1) as f32;
        out.iter_mut().for_each(|x| *x /= n);
    }

    /// Final vector of vocabulary word `id`: the average of its rows.
    pub fn word_vector(&self, id: u32) -> Vec<f32> {
        let mut v = vec![0.0; self.dim];
        Self::average_into(&self.input, self.dim, self.word_rows(id), &mut v);
        v
    }

    /// Vector of a word **not** in the vocabulary: the average of its n-gram rows.
    pub fn unseen_vector(&self, word: &str) -> Vec<f32> {
        let first_bucket = self.vocab_len as u32;
        let rows: Vec<u32> = ngram_buckets(word, &self.params)
            .into_iter()
            .map(|b| first_bucket + b)
            .collect();
        let mut v = vec![0.0; self.dim];
        Self::average_into(&self.input, self.dim, &rows, &mut v);
        v
    }

    /// All vocabulary vectors, row-major, for saving.
    pub fn vocab_matrix(&self) -> Vec<f32> {
        (0..self.vocab_len as u32)
            .flat_map(|id| self.word_vector(id))
            .collect()
    }
}

impl SkipGram for SubwordModel {
    fn dim(&self) -> usize {
        self.dim
    }

    fn train_pair(
        &mut self,
        center: u32,
        context: u32,
        negatives: &[u32],
        lr: f32,
        scratch: &mut [f32],
    ) -> StepLoss {
        let dim = self.dim;
        // Split the scratch buffer into the hidden vector h and the gradient e.
        // `split_at_mut` gives two non-overlapping `&mut` halves of one slice.
        let (hidden, work) = scratch.split_at_mut(dim);
        let i = center as usize;
        let rows = &self.rows[self.offsets[i]..self.offsets[i + 1]];
        Self::average_into(&self.input, dim, rows, hidden);
        work.fill(0.0);

        let mut step = StepLoss::default();
        let targets =
            std::iter::once((context, 1.0_f32)).chain(negatives.iter().map(|&n| (n, 0.0_f32)));
        for (target, label) in targets {
            if label == 0.0 && target == context {
                continue;
            }
            let t = target as usize;
            let u = &mut self.output[t * dim..(t + 1) * dim];
            let f = dot(hidden, u);
            let target_loss = if label == 1.0 {
                softplus(-f)
            } else {
                softplus(f)
            };
            step.loss += target_loss;
            step.targets += 1;
            if f.abs() >= MAX_EXP {
                if (label == 1.0) != (f > 0.0) {
                    step.wrong_skips += 1;
                    step.wrong_skip_loss += target_loss;
                }
                continue;
            }
            let g = (label - sigmoid(f)) * lr;
            add_scaled(work, g, u);
            add_scaled(u, g, hidden);
        }
        // The full gradient goes to the word row and to every n-gram row.
        for &r in rows {
            let r = r as usize;
            add_scaled(&mut self.input[r * dim..(r + 1) * dim], 1.0, work);
        }
        step
    }

    fn pair_loss(&self, center: u32, context: u32, negatives: &[u32]) -> f64 {
        let mut h = vec![0.0; self.dim];
        Self::average_into(&self.input, self.dim, self.word_rows(center), &mut h);
        let u = |id: u32| &self.output[id as usize * self.dim..(id as usize + 1) * self.dim];
        let mut loss = softplus(-dot(&h, u(context)));
        for &n in negatives.iter().filter(|&&n| n != context) {
            loss += softplus(dot(&h, u(n)));
        }
        loss
    }

    fn scratch_len(&self) -> usize {
        2 * self.dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngrams_of_a_short_word() {
        let g = char_ngrams("<cat>", 3, 6);
        assert_eq!(g, ["<ca", "cat", "at>", "<cat", "cat>", "<cat>"]);
        // Longer than the word: no n-grams of that length.
        assert!(char_ngrams("<a>", 4, 6).is_empty());
    }

    #[test]
    fn ngrams_count_characters_not_bytes() {
        // "é" is 2 bytes in UTF-8 but 1 character.
        let g = char_ngrams("<é>", 3, 3);
        assert_eq!(g, ["<é>"]);
    }

    #[test]
    fn fnv1a_known_values() {
        // Reference values of 32-bit FNV-1a.
        assert_eq!(fnv1a(b""), 0x811C_9DC5);
        assert_eq!(fnv1a(b"a"), 0xE40C_292C);
        assert_eq!(fnv1a(b"foobar"), 0xBF9C_F968);
    }

    #[test]
    fn related_words_share_buckets() {
        let p = SubwordParams::default();
        let a = ngram_buckets("reading", &p);
        let b = ngram_buckets("unreadable", &p);
        let shared = a.iter().filter(|x| b.contains(x)).count();
        assert!(shared >= 3, "read, rea, ead…: got {shared}");
    }

    fn toy_model() -> (Vocab, SubwordModel) {
        let vocab = Vocab::build("cat cats dog".split_whitespace(), 1);
        let params = SubwordParams {
            min_n: 3,
            max_n: 4,
            buckets: 1000,
        };
        let model = SubwordModel::new(&vocab, 8, params, &mut Rng::new(9));
        (vocab, model)
    }

    #[test]
    fn word_vector_is_average_of_its_rows() {
        let (vocab, m) = toy_model();
        let id = vocab.id("cat").expect("in vocab");
        let rows = m.word_rows(id).to_vec();
        // "<cat>" with n = 3..4: <ca cat at> <cat cat>  → 5 n-grams + the word row.
        assert_eq!(rows.len(), 6);
        let mut expected = vec![0.0_f32; 8];
        for &r in &rows {
            let r = r as usize;
            add_scaled(&mut expected, 1.0 / 6.0, &m.input[r * 8..(r + 1) * 8]);
        }
        for (a, b) in m.word_vector(id).iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn unseen_word_uses_only_ngrams() {
        let (_, m) = toy_model();
        // "cat" n-grams also cover "cats"' first ones, so they share rows; an unseen
        // word gets a non-zero vector from them.
        let v = m.unseen_vector("catty");
        assert!(v.iter().any(|&x| x != 0.0));
    }

    #[test]
    fn step_updates_every_row_by_the_same_gradient() {
        let (vocab, mut m) = toy_model();
        // Give the output vectors values so the gradient is non-zero.
        m.output
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = (i as f32 * 0.37).sin() * 0.1);
        let (cat, dog) = (vocab.id("cat").expect("v"), vocab.id("dog").expect("v"));
        let rows = m.word_rows(cat).to_vec();
        let before = m.input.clone();
        let mut scratch = vec![0.0; m.scratch_len()];
        m.train_pair(cat, dog, &[], 0.1, &mut scratch);
        let delta = |r: u32| -> Vec<f32> {
            let r = r as usize;
            (0..8)
                .map(|d| m.input[r * 8 + d] - before[r * 8 + d])
                .collect()
        };
        let first = delta(rows[0]);
        assert!(first.iter().any(|&x| x != 0.0));
        // Rows can repeat if two n-grams hash to the same bucket; skip those.
        for &r in rows.iter().skip(1) {
            if rows.iter().filter(|&&x| x == r).count() == 1 {
                for (a, b) in delta(r).iter().zip(&first) {
                    assert!((a - b).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn pair_loss_equals_step_loss() {
        let (vocab, mut m) = toy_model();
        m.output
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = (i as f32).cos() * 0.1);
        let (cat, dog, cats) = (
            vocab.id("cat").expect("v"),
            vocab.id("dog").expect("v"),
            vocab.id("cats").expect("v"),
        );
        let frozen = m.pair_loss(cat, dog, &[cats]);
        let mut scratch = vec![0.0; m.scratch_len()];
        let step = m.train_pair(cat, dog, &[cats], 0.1, &mut scratch);
        assert!((frozen - step.loss).abs() < 1e-9);
    }
}
