//! The deterministic parts of training, checked against gensim 4.4.0.
//!
//! Training itself is random (different random streams), so vectors cannot match
//! gensim's exactly; that comparison is statistical (`experiments/word2vec-baseline`).
//! What *can* match exactly: the vocabulary, subsampling and negative-sampling
//! probabilities, and the n-gram hashes of the fastText twist.
//!
//! The expected values were produced by running, in `python/.venv`:
//! ```python
//! from gensim.models import Word2Vec
//! from gensim.models.fasttext import ft_ngram_hashes
//! text = ("the cat sat on the mat the dog sat on the log the cat saw the dog "
//!         "a bird sang the cat ran the dog ran a cat").split()
//! m = Word2Vec(min_count=2, sample=0.1, negative=5, ns_exponent=0.75, workers=1)
//! m.build_vocab([text])
//! [(w, m.wv.get_vecattr(w, "count"), m.wv.get_vecattr(w, "sample_int") / 2**32)
//!  for w in m.wv.index_to_key]
//! list(m.cum_table)
//! ft_ngram_hashes("where", 3, 6, 2000000)
//! ```

use ferrum_ir_word2vec::subword::{SubwordParams, ngram_buckets};
use ferrum_ir_word2vec::{NegativeTable, Vocab};

const TEXT: &str = "the cat sat on the mat the dog sat on the log the cat saw the dog \
                    a bird sang the cat ran the dog ran a cat";

fn vocab() -> Vocab {
    Vocab::build(TEXT.split_whitespace(), 2)
}

#[test]
fn vocabulary_matches_gensim() {
    let v = vocab();
    // gensim: the 8, cat 4, dog 3, then four words with count 2 (ran, a, on, sat).
    assert_eq!(v.len(), 7);
    assert_eq!(v.total(), 23);
    assert_eq!(&v.words()[..3], ["the", "cat", "dog"]);
    assert_eq!([v.count(0), v.count(1), v.count(2)], [8, 4, 3]);
    // Ties: gensim keeps first-seen-ish order, we sort alphabetically. Same set and counts.
    let mut tied: Vec<&str> = v.words()[3..].iter().map(String::as_str).collect();
    tied.sort_unstable();
    assert_eq!(tied, ["a", "on", "ran", "sat"]);
    assert!((3..7).all(|id| v.count(id) == 2));
}

#[test]
fn subsampling_keep_probability_matches_gensim() {
    let keep = vocab().keep_probabilities(0.1);
    // gensim stores the probability as an integer out of 2^32 (`sample_int`), so it
    // agrees to about 2.3e-10.
    assert!(
        (keep[0] - 0.823_690_264_485_776_4).abs() < 1e-9,
        "{}",
        keep[0]
    );
    // Every other word has keep >= 1 → always kept (gensim: 0.99999999977 = (2^32 - 1) / 2^32).
    assert!(keep[1..].iter().all(|&p| p == 1.0));
}

#[test]
fn negative_sampling_probabilities_match_gensim() {
    let v = vocab();
    let table = NegativeTable::new(&v, 0.75).expect("non-empty");
    // gensim's cumulative table (domain 2^31 - 1), in gensim's word order.
    let cum: [u64; 7] = [
        615_673_336,
        981_754_891,
        1_276_790_066,
        1_494_463_461,
        1_712_136_856,
        1_929_810_252,
        2_147_483_647,
    ];
    let gensim_order = ["the", "cat", "dog", "ran", "a", "on", "sat"];
    let total = cum[6] as f64;
    for (i, word) in gensim_order.iter().enumerate() {
        let start = if i == 0 { 0 } else { cum[i - 1] };
        let expected = (cum[i] - start) as f64 / total;
        let ours = table.probability(v.id(word).expect("in vocabulary"));
        // Both round to integers (gensim to 1/2^31, ours to 1/2^40).
        assert!(
            (ours - expected).abs() < 1e-8,
            "{word}: {ours} vs {expected}"
        );
    }
}

/// Sorted copy, so lists can be compared as collections of values.
fn sorted(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    v
}

#[test]
fn ngram_hashes_match_gensim() {
    // For ASCII words, our FNV-1a buckets equal gensim's `ft_ngram_hashes`. The
    // *order* differs: gensim lists n-grams by start position, then length
    // (`<wh`, `<whe`, `<wher`, …); ours by length, then position. A word's vector
    // is a sum over its n-grams, so order does not affect the model.
    let p = SubwordParams::default();
    let gensim_where = vec![
        167_652, 989_715, 1_526_707, 1_071_586, 420_941, 312_621, 969_176, 121_234, 1_473_420,
        1_540_811, 114_991, 1_529_033, 1_568_469, 867_498,
    ];
    assert_eq!(sorted(ngram_buckets("where", &p)), sorted(gensim_where));
    let gensim_cat = vec![916_747, 1_988_973, 1_428_137, 289_031, 1_127_995, 351_106];
    assert_eq!(sorted(ngram_buckets("cat", &p)), sorted(gensim_cat));
    // "unreadable": 34 n-grams. gensim's first is `<un` and its last is `ble>`,
    // which are our first 3-gram and our last 4-gram.
    let unreadable = ngram_buckets("unreadable", &p);
    assert_eq!(unreadable.len(), 34);
    assert!(unreadable.contains(&1_009_772) && unreadable.contains(&1_646_844));
}
