//! The two embedding matrices and the training step (skip-gram, negative sampling).
//!
//! Each word has two vectors of length `dim`, stored as rows of two flat matrices:
//! - `input` ($v_w$): the embedding we keep and evaluate;
//! - `output` ($u_c$): used only during training.
//!
//! **One training step** for a (center `w`, context `c`) pair with negatives `n_i`:
//!
//! ```text
//! for each target t in [c (label 1), n_1 .. n_k (label 0)]:
//!     f  = u_t · v_w
//!     g  = (label - σ(f)) · lr        // = -lr · ∂L/∂f
//!     e += g · u_t                    // gradient for v_w, applied at the end
//!     u_t += g · v_w                  // uses v_w *before* this step's update
//! v_w += e
//! ```
//!
//! with loss L = -log σ(u_c·v_w) - Σ log σ(-u_n·v_w). This is the inner loop of
//! word2vec.c and of gensim's `fast_sentence_sg_neg`, written out.
//!
//! **Rule copied from gensim:** if |f| ≥ 6, the target is skipped (σ is then
//! within 0.25% of 0 or 1, so the gradient is tiny). word2vec.c instead clamps σ
//! to exactly 0 or 1. A negative equal to the true context is skipped too.
//!
//! **Roles:** our input vector is the center word's, as in the paper. gensim's loop
//! uses the context word's input vector to predict the center word. Over an epoch
//! both see the same pairs in both directions, so this should not change quality.

use crate::rng::Rng;
use crate::train::SkipGram;

/// Targets with |u·v| at or beyond this are skipped (gensim's `MAX_EXP`).
pub const MAX_EXP: f32 = 6.0;

/// What one training step saw, for logging. Adding these up per epoch shows
/// how many targets the |f| ≥ 6 rule skipped while still on the wrong side.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepLoss {
    /// Loss of the pair (positive + negatives), before the update.
    pub loss: f64,
    /// Targets scored (the positive plus the negatives not equal to it).
    pub targets: u32,
    /// Skipped targets on the wrong side: a negative with f ≥ 6 or a positive with f ≤ -6.
    /// Their loss is ≥ 6 and, being skipped, they get no gradient.
    pub wrong_skips: u32,
    /// The part of `loss` that comes from those wrong-side skips.
    pub wrong_skip_loss: f64,
}

/// Input and output vectors for every word, `vocab_len × dim`, row-major.
///
/// Python comparison: two NumPy arrays of shape `(vocab_len, dim)`. Here each is a
/// flat `Vec<f32>`, and row `i` is the slice `[i * dim .. (i + 1) * dim]`.
#[derive(Debug, Clone)]
pub struct Model {
    dim: usize,
    input: Vec<f32>,
    output: Vec<f32>,
}

impl Model {
    /// Input vectors uniform in [-0.5, 0.5) / dim; output vectors zero (word2vec.c, gensim).
    pub fn new(vocab_len: usize, dim: usize, rng: &mut Rng) -> Self {
        let scale = 1.0 / dim as f32;
        let input = (0..vocab_len * dim)
            .map(|_| (rng.next_f32() - 0.5) * scale)
            .collect();
        Self {
            dim,
            input,
            output: vec![0.0; vocab_len * dim],
        }
    }

    /// Build a model from given matrices (for tests and for loading saved vectors).
    /// Returns `None` if a matrix length is not a multiple of `dim`, or they differ.
    pub fn from_parts(dim: usize, input: Vec<f32>, output: Vec<f32>) -> Option<Self> {
        (dim > 0 && input.len().is_multiple_of(dim) && input.len() == output.len())
            .then_some(Self { dim, input, output })
    }

    /// Vector length.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of words (rows).
    pub fn len(&self) -> usize {
        self.input.len() / self.dim
    }

    /// True if the model has no words.
    pub fn is_empty(&self) -> bool {
        self.input.is_empty()
    }

    /// The embedding (input vector) of word `id`.
    pub fn vector(&self, id: u32) -> &[f32] {
        let start = id as usize * self.dim;
        &self.input[start..start + self.dim]
    }

    /// The output vector of word `id` (training only; exposed for tests).
    pub fn output_vector(&self, id: u32) -> &[f32] {
        let start = id as usize * self.dim;
        &self.output[start..start + self.dim]
    }

    /// The whole output matrix, row-major (for saving a model).
    pub fn output_matrix(&self) -> &[f32] {
        &self.output
    }

    /// The whole input matrix, row-major (for saving).
    pub fn input_matrix(&self) -> &[f32] {
        &self.input
    }

    /// Loss of `(center, context)` with these negatives, **without** updating.
    /// Same terms as [`Model::train_pair`]; used for a fixed evaluation sample.
    pub fn pair_loss(&self, center: u32, context: u32, negatives: &[u32]) -> f64 {
        let v = self.vector(center);
        let mut loss = softplus(-dot(v, self.output_vector(context)));
        for &n in negatives.iter().filter(|&&n| n != context) {
            loss += softplus(dot(v, self.output_vector(n)));
        }
        loss
    }

    /// One SGD step for `(center, context)` with the given negatives.
    ///
    /// `work` is a scratch buffer of length `dim`, passed in so the hot loop does
    /// not allocate (a `Vec` per pair would mean ~100M allocations per epoch).
    /// Returns the pair's loss (computed before the update) and skip counts.
    pub fn train_pair(
        &mut self,
        center: u32,
        context: u32,
        negatives: &[u32],
        lr: f32,
        work: &mut [f32],
    ) -> StepLoss {
        let dim = self.dim;
        // Borrow the two matrices separately. Rust allows a mutable borrow of
        // `self.input` and one of `self.output` at the same time because they are
        // different fields: the compiler can see they never overlap.
        let input = &mut self.input;
        let output = &mut self.output;
        let row = |id: u32| id as usize * dim..(id as usize + 1) * dim;

        let v = &mut input[row(center)];
        work.fill(0.0);
        let mut step = StepLoss::default();

        // `std::iter::once(..).chain(..)`: the positive target first, then the negatives,
        // as one sequence of (target, label) without building a new Vec.
        let targets =
            std::iter::once((context, 1.0_f32)).chain(negatives.iter().map(|&n| (n, 0.0_f32)));
        for (target, label) in targets {
            if label == 0.0 && target == context {
                continue;
            }
            let u = &mut output[row(target)];
            let f = dot(v, u);
            // Loss uses the exact log-sigmoid, also for skipped targets.
            let target_loss = if label == 1.0 {
                softplus(-f)
            } else {
                softplus(f)
            };
            step.loss += target_loss;
            step.targets += 1;
            if f.abs() >= MAX_EXP {
                // Wrong side: the label says 1 but f is very negative, or vice versa.
                if (label == 1.0) != (f > 0.0) {
                    step.wrong_skips += 1;
                    step.wrong_skip_loss += target_loss;
                }
                continue;
            }
            let g = (label - sigmoid(f)) * lr;
            add_scaled(work, g, u); // e += g · u_t  (old u_t)
            add_scaled(u, g, v); // u_t += g · v_w  (old v_w)
        }
        add_scaled(v, 1.0, work); // v_w += e
        step
    }
}

/// Plain word2vec as a [`SkipGram`]: each method forwards to the one above.
impl SkipGram for Model {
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
        // `Model::train_pair(self, ..)` names the inherent method explicitly; plain
        // `self.train_pair(..)` would be ambiguous with this trait method.
        Model::train_pair(self, center, context, negatives, lr, scratch)
    }

    fn pair_loss(&self, center: u32, context: u32, negatives: &[u32]) -> f64 {
        Model::pair_loss(self, center, context, negatives)
    }
}

/// Dot product of two equal-length slices.
///
/// Four independent sums let the compiler use SIMD instructions: with a single
/// running `f32` sum it must keep the exact left-to-right order, because float
/// addition is not associative, and that order blocks vectorisation.
///
/// `as_chunks::<4>()` splits a slice into fixed-size arrays `[f32; 4]` plus the
/// leftover elements. The `4` is a *const generic*: the size is part of the type,
/// so the compiler knows each chunk has exactly 4 elements and needs no bounds checks.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (chunks_a, tail_a) = a.as_chunks::<4>();
    let (chunks_b, tail_b) = b.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for k in 0..4 {
            sums[k] += ca[k] * cb[k];
        }
    }
    let tail: f32 = tail_a.iter().zip(tail_b).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + tail
}

/// `y += a · x` (BLAS calls this "saxpy").
pub fn add_scaled(y: &mut [f32], a: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    // `iter_mut` hands out `&mut f32` to each element of y, one at a time.
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// σ(x) = 1 / (1 + e^-x).
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ln(1 + e^x) without overflow: equals -ln σ(-x). Computed in f64 for the loss sum.
pub(crate) fn softplus(x: f32) -> f64 {
    let x = f64::from(x);
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3-word, 2-dim model with chosen values, so results can be worked out by hand.
    fn tiny() -> Model {
        let input = vec![0.1, 0.2, /* w1 */ 0.3, -0.1, /* w2 */ 0.0, 0.5];
        let output = vec![0.2, 0.0, /* w1 */ -0.3, 0.4, /* w2 */ 0.1, 0.1];
        Model::from_parts(2, input, output).expect("valid shapes")
    }

    #[test]
    fn one_step_matches_hand_computation() {
        // center 0, context 1, one negative 2, lr 0.5.
        let mut m = tiny();
        let mut work = [0.0; 2];
        let v = [0.1_f32, 0.2];
        let (u1, u2) = ([-0.3_f32, 0.4], [0.1_f32, 0.1]);
        // f1 = -0.03 + 0.08 = 0.05;  f2 = 0.01 + 0.02 = 0.03
        let g1 = (1.0 - sigmoid(0.05)) * 0.5;
        let g2 = (0.0 - sigmoid(0.03)) * 0.5;
        let loss = m.train_pair(0, 1, &[2], 0.5, &mut work);

        let expect_v = [
            v[0] + g1 * u1[0] + g2 * u2[0],
            v[1] + g1 * u1[1] + g2 * u2[1],
        ];
        let expect_u1 = [u1[0] + g1 * v[0], u1[1] + g1 * v[1]];
        let expect_u2 = [u2[0] + g2 * v[0], u2[1] + g2 * v[1]];
        for (got, want) in [
            (m.vector(0), &expect_v),
            (m.output_vector(1), &expect_u1),
            (m.output_vector(2), &expect_u2),
        ] {
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 1e-7, "{got:?} vs {want:?}");
            }
        }
        let expect_loss = -(f64::from(sigmoid(0.05))).ln() - (1.0 - f64::from(sigmoid(0.03))).ln();
        assert!((loss.loss - expect_loss).abs() < 1e-6);
        assert_eq!((loss.targets, loss.wrong_skips), (2, 0));
        // pair_loss on the model *before* the step gives the same number.
        assert!((tiny().pair_loss(0, 1, &[2]) - loss.loss).abs() < 1e-12);
        // Untouched: the other input vectors.
        assert_eq!(m.vector(1), [0.3, -0.1]);
    }

    /// Loss of one pair as a pure function of the parameters, in f64.
    fn pair_loss(v: &[f64], u_pos: &[f64], u_neg: &[f64]) -> f64 {
        let d = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let ls = |x: f64| -(1.0 / (1.0 + (-x).exp())).ln(); // -log σ(x)
        ls(d(v, u_pos)) + ls(-d(v, u_neg))
    }

    #[test]
    fn update_equals_minus_lr_times_numeric_gradient() {
        // Finite differences: ∂L/∂θ ≈ (L(θ + h) - L(θ - h)) / 2h for each parameter.
        // A step with learning rate lr should move each parameter by -lr · ∂L/∂θ.
        let lr = 1e-3_f32;
        let h = 1e-5_f64;
        let before = tiny();
        let mut after = before.clone();
        let mut work = [0.0; 2];
        after.train_pair(0, 1, &[2], lr, &mut work);

        let to64 = |s: &[f32]| s.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
        let (v, up, un) = (
            to64(before.vector(0)),
            to64(before.output_vector(1)),
            to64(before.output_vector(2)),
        );
        // (which parameter block, its values before, its values after)
        let blocks: [(usize, &[f64], &[f32]); 3] = [
            (0, &v, after.vector(0)),
            (1, &up, after.output_vector(1)),
            (2, &un, after.output_vector(2)),
        ];
        for (block, values, updated) in blocks {
            for k in 0..values.len() {
                let mut plus = [v.clone(), up.clone(), un.clone()];
                let mut minus = [v.clone(), up.clone(), un.clone()];
                plus[block][k] += h;
                minus[block][k] -= h;
                let numeric = (pair_loss(&plus[0], &plus[1], &plus[2])
                    - pair_loss(&minus[0], &minus[1], &minus[2]))
                    / (2.0 * h);
                let step = f64::from(updated[k]) - values[k];
                let analytic = -step / f64::from(lr);
                assert!(
                    (analytic - numeric).abs() < 1e-3,
                    "block {block}, dim {k}: analytic {analytic}, numeric {numeric}"
                );
            }
        }
    }

    #[test]
    fn negative_equal_to_context_is_skipped() {
        let mut a = tiny();
        let mut b = tiny();
        let mut work = [0.0; 2];
        let la = a.train_pair(0, 1, &[1], 0.5, &mut work);
        let lb = b.train_pair(0, 1, &[], 0.5, &mut work);
        assert_eq!(a.vector(0), b.vector(0));
        assert_eq!(la, lb);
    }

    #[test]
    fn large_dot_products_are_skipped() {
        // v·u = 10 ≥ MAX_EXP: no update, but the loss is still counted.
        let mut m = Model::from_parts(1, vec![5.0, 0.0], vec![0.0, 2.0]).expect("shapes");
        let mut work = [0.0];
        let loss = m.train_pair(0, 1, &[], 0.1, &mut work);
        assert_eq!(m.vector(0), [5.0]);
        assert_eq!(m.output_vector(1), [2.0]);
        assert!(loss.loss > 0.0 && loss.loss < 1e-4);
        assert_eq!(loss.wrong_skips, 0, "right side: positive with f = 10");
        // A negative with f = 10 is skipped on the wrong side, with loss ≈ 10.
        let wrong = m.train_pair(0, 0, &[1], 0.1, &mut work);
        assert_eq!(wrong.wrong_skips, 1);
        assert!(wrong.wrong_skip_loss > 9.9);
    }

    #[test]
    fn dot_handles_remainders() {
        let a: Vec<f32> = (1..=7).map(|x| x as f32).collect();
        assert_eq!(dot(&a, &a), 140.0); // 1 + 4 + ... + 49
    }

    #[test]
    fn init_is_scaled_uniform_and_output_zero() {
        let m = Model::new(100, 10, &mut Rng::new(5));
        assert!(m.input_matrix().iter().all(|x| (-0.05..0.05).contains(x)));
        assert!((0..100).all(|id| m.output_vector(id).iter().all(|&x| x == 0.0)));
        assert!(Model::from_parts(3, vec![0.0; 4], vec![0.0; 4]).is_none());
    }
}
