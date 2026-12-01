//! Turning a stream of word ids into (center, context) training pairs.
//!
//! Three steps, the same as in gensim's skip-gram:
//! 1. **Sentences:** text8 is one 17M-word line, so it is cut into chunks of
//!    10,000 words (gensim's `Text8Corpus` does the same). Windows never cross a chunk.
//! 2. **Subsampling:** each occurrence of word `w` is kept with probability
//!    `keep[w]` (see [`crate::vocab`]), drawn afresh every epoch.
//! 3. **Dynamic window:** for each center word draw `b` in `[0, window)` and look
//!    `window - b` words to each side. On average near words are used more often
//!    than far ones, a cheap way to weight by distance.

use crate::rng::Rng;

/// gensim's `MAX_WORDS_IN_BATCH`, also the sentence length of `Text8Corpus`.
pub const SENTENCE_LEN: usize = 10_000;

/// Keep each word id with its keep probability; returns the survivors in order.
///
/// `ids: &[u32]` borrows the sentence read-only; the result is a new `Vec`.
pub fn subsample(ids: &[u32], keep: &[f64], rng: &mut Rng) -> Vec<u32> {
    ids.iter()
        .copied()
        // One draw per word, even when keep = 1.0 (always passes since next_f64 < 1):
        // the random stream then doesn't depend on which words are frequent.
        .filter(|&id| rng.next_f64() < keep[id as usize])
        .collect()
}

/// Call `f(center, context)` for every training pair in one (subsampled) sentence.
///
/// `f: impl FnMut(u32, u32)` is a closure the caller passes in, like a Python
/// callback. `FnMut` means it may change captured state (e.g. update vectors or
/// push to a list). Passing a closure instead of returning a `Vec` of pairs avoids
/// storing ~100 pairs per word.
pub fn for_each_pair(sentence: &[u32], window: usize, rng: &mut Rng, mut f: impl FnMut(u32, u32)) {
    for (pos, &center) in sentence.iter().enumerate() {
        // Effective window in 1..=window.
        let reach = window - rng.below(window as u64) as usize;
        // `saturating_sub` stops at 0 instead of underflowing (usize can't be negative).
        let start = pos.saturating_sub(reach);
        let end = (pos + reach + 1).min(sentence.len());
        for (ctx_pos, &context) in sentence.iter().enumerate().take(end).skip(start) {
            if ctx_pos != pos {
                f(center, context);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_of_one_gives_neighbours_only() {
        let mut rng = Rng::new(0);
        let mut pairs = Vec::new();
        // window = 1: reach is always 1 (b can only be 0).
        for_each_pair(&[10, 11, 12], 1, &mut rng, |c, x| pairs.push((c, x)));
        assert_eq!(pairs, [(10, 11), (11, 10), (11, 12), (12, 11)]);
    }

    #[test]
    fn dynamic_window_reaches_every_size() {
        // Count how far context words are from the center, over many sentences.
        let sentence: Vec<u32> = (0..50).collect();
        let mut rng = Rng::new(1);
        let mut by_distance = [0u32; 6];
        for _ in 0..200 {
            for_each_pair(&sentence, 5, &mut rng, |c, x| {
                by_distance[c.abs_diff(x) as usize] += 1;
            });
        }
        assert_eq!(by_distance[0], 0, "a word is never its own context");
        // Distance d is used when reach >= d: probability (6 - d) / 5. So counts fall with d.
        assert!(by_distance[1] > by_distance[3] && by_distance[3] > by_distance[5]);
        assert!(by_distance[5] > 0);
        let ratio = f64::from(by_distance[5]) / f64::from(by_distance[1]);
        assert!(
            (ratio - 0.2).abs() < 0.03,
            "expected about 1/5, got {ratio}"
        );
    }

    #[test]
    fn subsample_keeps_about_keep_fraction() {
        let ids = vec![0u32; 100_000];
        let mut rng = Rng::new(2);
        let kept = subsample(&ids, &[0.25], &mut rng).len();
        assert!((24_000..26_000).contains(&kept), "{kept}");
        assert_eq!(subsample(&ids, &[1.0], &mut rng).len(), ids.len());
    }
}
