//! Drawing "negative" words for negative sampling.
//!
//! For every true (center, context) pair, training also shows the model a few
//! random words that should *not* be predicted. They are drawn with probability
//! proportional to count^0.75 (Mikolov et al. 2013). The power 0.75 flattens the
//! distribution: rare words get picked more often than their raw frequency.
//!
//! word2vec.c fills a 100-million-entry table and indexes it at random (400 MB).
//! We do what gensim does: a **cumulative table** with one entry per word, then a
//! binary search for a random point. That's O(log V) per draw instead of O(1),
//! but 71K × 8 bytes instead of 400 MB.
//!
//! Python comparison: `bisect.bisect_right(cum_table, random.randrange(cum_table[-1]))`.

use crate::Vocab;
use crate::rng::Rng;

/// Cumulative count^power weights, scaled to integers.
#[derive(Debug, Clone)]
pub struct NegativeTable {
    /// `cumulative[i]` = sum of the weights of words `0..=i`.
    cumulative: Vec<u64>,
}

impl NegativeTable {
    /// Build the table from vocabulary counts. `power` is 0.75 in word2vec.
    /// Returns `None` for an empty vocabulary (nothing could be drawn).
    pub fn new(vocab: &Vocab, power: f64) -> Option<Self> {
        if vocab.is_empty() {
            return None;
        }
        let weights: Vec<f64> = (0..vocab.len())
            .map(|id| (vocab.count(id as u32) as f64).powf(power))
            .collect();
        let sum: f64 = weights.iter().sum();
        // Scale so the total is about 2^40: fine-grained enough that every word,
        // however rare, gets a non-zero integer share.
        let scale = (1u64 << 40) as f64 / sum;
        let mut running = 0u64;
        let cumulative = weights
            .iter()
            .map(|w| {
                // `max(1)`: a word in the vocabulary must always be drawable.
                running += ((w * scale).round() as u64).max(1);
                running
            })
            .collect();
        Some(Self { cumulative })
    }

    /// Draw one word id.
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        // `last()` is `Some` because `new` refuses an empty vocabulary.
        let total = *self.cumulative.last().expect("table is non-empty");
        let point = rng.below(total);
        // `partition_point` is binary search: the first index whose cumulative
        // value is > point. That word's slice of [0, total) contains `point`.
        self.cumulative.partition_point(|&c| c <= point) as u32
    }

    /// Probability of drawing word `id` (for tests and checks).
    pub fn probability(&self, id: u32) -> f64 {
        let i = id as usize;
        let start = if i == 0 { 0 } else { self.cumulative[i - 1] };
        let total = *self.cumulative.last().expect("table is non-empty");
        (self.cumulative[i] - start) as f64 / total as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_follow_count_power() {
        // a ×8, b ×1: weights 8^0.75 ≈ 4.757 and 1.
        let vocab = Vocab::build("a a a a a a a a b".split_whitespace(), 1);
        let table = NegativeTable::new(&vocab, 0.75).expect("non-empty");
        let wa = 8f64.powf(0.75);
        assert!((table.probability(0) - wa / (wa + 1.0)).abs() < 1e-9);
        assert!((table.probability(0) + table.probability(1) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn draws_match_probabilities() {
        let vocab = Vocab::build("a a a a a a a a b b c".split_whitespace(), 1);
        let table = NegativeTable::new(&vocab, 0.75).expect("non-empty");
        let mut rng = Rng::new(3);
        let n = 200_000;
        let mut seen = [0u32; 3];
        for _ in 0..n {
            seen[table.sample(&mut rng) as usize] += 1;
        }
        for (id, &count) in seen.iter().enumerate() {
            let observed = f64::from(count) / f64::from(n);
            assert!(
                (observed - table.probability(id as u32)).abs() < 0.005,
                "word {id}: {observed}"
            );
        }
    }

    #[test]
    fn empty_vocabulary_gives_no_table() {
        let vocab = Vocab::build("rare".split_whitespace(), 5);
        assert!(NegativeTable::new(&vocab, 0.75).is_none());
    }
}
