//! The vocabulary: which words get a vector, how often each occurs, and
//! how likely each is to be kept by subsampling.
//!
//! - Words seen fewer than `min_count` times are dropped (no vector).
//! - Each kept word gets an id `0..len()`, ordered by count, most frequent first
//!   (ties broken alphabetically so the order is deterministic).
//! - **Subsampling** (Mikolov et al. 2013): very frequent words like "the" carry
//!   little information, so each occurrence is skipped at random during training.
//!   We use gensim's keep probability so results are comparable:
//!
//!   keep(w) = (sqrt(c / (s·T)) + 1) · (s·T) / c,  capped at 1
//!
//!   where `c` is the word's count, `s` the `sample` setting (1e-3) and `T` the
//!   total count of all vocabulary words.

use std::collections::HashMap;

/// Word ↔ id mapping with counts. Built once from the corpus, then read-only.
///
/// Python comparison: like a `dict[str, int]` plus two parallel lists,
/// `words[id]` and `counts[id]`.
#[derive(Debug, Clone)]
pub struct Vocab {
    words: Vec<String>,
    counts: Vec<u64>,
    /// Look up a word's id. `u32` keeps ids small: 4 bytes instead of 8 for `usize`.
    ids: HashMap<String, u32>,
    total: u64,
}

impl Vocab {
    /// Count every token and keep those seen at least `min_count` times.
    ///
    /// `tokens` is anything that yields `&str`, e.g. `text.split_whitespace()`.
    /// The `'a` lifetime says: the borrowed strings live at least as long as
    /// this call. We copy each kept word into an owned `String`, so the
    /// finished `Vocab` does not borrow from the corpus.
    pub fn build<'a>(tokens: impl IntoIterator<Item = &'a str>, min_count: u64) -> Self {
        // Count with borrowed keys first: no allocation per occurrence, only per
        // distinct word. (17M tokens but ~254K distinct words in text8.)
        let mut counter: HashMap<&'a str, u64> = HashMap::new();
        for token in tokens {
            // `entry` finds or inserts in one hash lookup, like
            // `counter[token] = counter.get(token, 0) + 1` in Python.
            *counter.entry(token).or_insert(0) += 1;
        }

        let mut kept: Vec<(&str, u64)> = counter
            .into_iter()
            .filter(|&(_, count)| count >= min_count)
            .collect();
        // Count descending, then word ascending. `cmp` returns an `Ordering`;
        // `then_with` breaks ties (like sorting by the tuple `(-count, word)` in Python).
        kept.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        let words: Vec<String> = kept.iter().map(|&(w, _)| w.to_owned()).collect();
        let counts: Vec<u64> = kept.iter().map(|&(_, c)| c).collect();
        let ids = words
            .iter()
            .enumerate()
            // A vocabulary larger than u32::MAX (4 billion) words is not a real case;
            // `try_from` would still catch it instead of silently wrapping.
            .map(|(i, w)| (w.clone(), u32::try_from(i).expect("vocabulary fits in u32")))
            .collect();
        let total = counts.iter().sum();
        Self {
            words,
            counts,
            ids,
            total,
        }
    }

    /// Rebuild a vocabulary from (word, count) entries **in the given id order**
    /// (used when loading a saved model). Returns `None` if a word repeats.
    pub fn from_counts(entries: Vec<(String, u64)>) -> Option<Self> {
        let mut ids = HashMap::with_capacity(entries.len());
        for (i, (word, _)) in entries.iter().enumerate() {
            // `insert` returns the previous value if the key was already present.
            if ids.insert(word.clone(), u32::try_from(i).ok()?).is_some() {
                return None;
            }
        }
        // `unzip` splits a list of pairs into two lists, like `zip(*pairs)` in Python.
        let (words, counts): (Vec<String>, Vec<u64>) = entries.into_iter().unzip();
        let total = counts.iter().sum();
        Some(Self {
            words,
            counts,
            ids,
            total,
        })
    }

    /// Number of words in the vocabulary.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// True if no word reached `min_count`.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Sum of the counts of all vocabulary words (dropped words excluded).
    pub fn total(&self) -> u64 {
        self.total
    }

    /// The id of `word`, or `None` if it is not in the vocabulary.
    pub fn id(&self, word: &str) -> Option<u32> {
        // `copied` turns `Option<&u32>` into `Option<u32>`: u32 is `Copy`, so
        // handing out a copy is cheaper and simpler than handing out a reference.
        self.ids.get(word).copied()
    }

    /// The word with this id. Panics if `id >= len()`, like indexing a Python list.
    pub fn word(&self, id: u32) -> &str {
        &self.words[id as usize]
    }

    /// How often the word with this id occurs in the corpus.
    pub fn count(&self, id: u32) -> u64 {
        self.counts[id as usize]
    }

    /// All words in id order (most frequent first).
    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// Turn tokens into ids, skipping words outside the vocabulary.
    ///
    /// Like gensim, dropped words simply vanish: their neighbours become adjacent.
    pub fn encode<'a>(&self, tokens: impl IntoIterator<Item = &'a str>) -> Vec<u32> {
        // `filter_map` = map + drop the `None`s, in one pass.
        tokens.into_iter().filter_map(|t| self.id(t)).collect()
    }

    /// Probability of keeping each word during training, indexed by id.
    ///
    /// `sample <= 0` turns subsampling off (every word kept), as in gensim.
    pub fn keep_probabilities(&self, sample: f64) -> Vec<f64> {
        if sample <= 0.0 {
            return vec![1.0; self.len()];
        }
        // Precision note: counts reach millions, so we compute in f64.
        let threshold = sample * self.total as f64;
        self.counts
            .iter()
            .map(|&count| {
                let c = count as f64;
                ((c / threshold).sqrt() + 1.0) * threshold / c
            })
            // `min(1.0)`: rare words get values above 1; they are always kept.
            .map(|p| p.min(1.0))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Vocab {
        // the ×4, cat ×2, sat ×2, mat ×1
        Vocab::build("the cat sat the mat the cat sat the".split_whitespace(), 2)
    }

    #[test]
    fn drops_rare_words_and_orders_by_count() {
        let v = toy();
        assert_eq!(v.words(), ["the", "cat", "sat"]);
        assert_eq!(v.id("mat"), None);
        assert_eq!(v.count(0), 4);
        // Tie between cat and sat (2 each): alphabetical.
        assert_eq!(v.id("cat"), Some(1));
        assert_eq!(v.total(), 8);
    }

    #[test]
    fn from_counts_keeps_order_and_rejects_repeats() {
        let v = toy();
        let entries = (0..v.len() as u32)
            .map(|i| (v.word(i).to_owned(), v.count(i)))
            .collect();
        let back = Vocab::from_counts(entries).expect("no repeats");
        assert_eq!(back.words(), v.words());
        assert_eq!(back.total(), v.total());
        assert_eq!(back.id("sat"), v.id("sat"));
        assert!(Vocab::from_counts(vec![("a".into(), 1), ("a".into(), 2)]).is_none());
    }

    #[test]
    fn encode_skips_unknown_words() {
        let v = toy();
        assert_eq!(v.encode("the mat cat dog".split_whitespace()), [0, 1]);
    }

    #[test]
    fn keep_probability_matches_formula() {
        let v = toy();
        let sample = 0.1;
        let p = v.keep_probabilities(sample);
        // "the": count 4, threshold 0.1 × 8 = 0.8.
        let expected = ((4.0_f64 / 0.8).sqrt() + 1.0) * 0.8 / 4.0;
        assert!((p[0] - expected).abs() < 1e-12);
        assert!(p[0] < 1.0);
        // Off when sample is 0.
        assert!(v.keep_probabilities(0.0).iter().all(|&x| x == 1.0));
    }
}
