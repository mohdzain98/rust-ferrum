//! Trained word vectors: save, load, nearest neighbours and analogies.
//!
//! After training only the input vectors matter, so [`Embeddings`] holds just
//! those, with the words. It is what gensim calls `KeyedVectors`.
//!
//! **File format** (`docs/formats.md` §8): word2vec *text* format.
//! ```text
//! 71290 100
//! the 0.0123 -0.456 ...
//! of ...
//! ```
//! gensim reads it with `KeyedVectors.load_word2vec_format(path, binary=False)`.
//! Rust's `{}` formatting of an `f32` prints the shortest text that parses back to
//! the *same* `f32`, so save → load is exact.
//!
//! **Similarity** is cosine: the dot product of the two vectors divided by both
//! lengths. We store a unit-length copy of every vector once, so a cosine is a
//! single dot product.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::model::{Model, dot};
use crate::vocab::Vocab;

/// Words and their vectors, plus unit-length copies for cosine similarity.
#[derive(Debug, Clone)]
pub struct Embeddings {
    words: Vec<String>,
    ids: HashMap<String, u32>,
    dim: usize,
    /// Raw vectors, row-major (`words.len() × dim`), as saved.
    vectors: Vec<f32>,
    /// Each row scaled to length 1 (a zero vector stays zero).
    unit: Vec<f32>,
}

/// A neighbour: the word and its cosine similarity to the query.
#[derive(Debug, Clone, PartialEq)]
pub struct Neighbor {
    pub word: String,
    pub similarity: f32,
}

/// Why a vector file could not be read.
///
/// Python comparison: instead of raising different exception types, a function
/// returns one enum whose variants say what went wrong.
#[derive(Debug)]
pub enum LoadError {
    Io(io::Error),
    /// Line number (1-based) and what is wrong with it.
    Format {
        line: usize,
        message: String,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Format { line, message } => write!(f, "line {line}: {message}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Lets `?` turn an `io::Error` into a `LoadError` automatically.
impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl Embeddings {
    /// Build from words and a flat row-major matrix. `None` if the shapes disagree.
    pub fn new(words: Vec<String>, dim: usize, vectors: Vec<f32>) -> Option<Self> {
        if dim == 0 || vectors.len() != words.len() * dim {
            return None;
        }
        let ids = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i as u32))
            .collect();
        let mut unit = vectors.clone();
        // `chunks_exact_mut(dim)`: one mutable row at a time.
        for row in unit.chunks_exact_mut(dim) {
            let norm = dot(row, row).sqrt();
            if norm > 0.0 {
                row.iter_mut().for_each(|x| *x /= norm);
            }
        }
        Some(Self {
            words,
            ids,
            dim,
            vectors,
            unit,
        })
    }

    /// The input vectors of a trained model, in vocabulary order.
    pub fn from_model(vocab: &Vocab, model: &Model) -> Option<Self> {
        Self::new(
            vocab.words().to_vec(),
            model.dim(),
            model.input_matrix().to_vec(),
        )
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn words(&self) -> &[String] {
        &self.words
    }

    /// The raw vector of `word`, or `None` if unknown.
    pub fn vector(&self, word: &str) -> Option<&[f32]> {
        let i = *self.ids.get(word)? as usize;
        Some(&self.vectors[i * self.dim..(i + 1) * self.dim])
    }

    fn unit_row(&self, i: usize) -> &[f32] {
        &self.unit[i * self.dim..(i + 1) * self.dim]
    }

    /// Cosine similarity of two words, or `None` if either is unknown.
    pub fn similarity(&self, a: &str, b: &str) -> Option<f32> {
        let (i, j) = (*self.ids.get(a)? as usize, *self.ids.get(b)? as usize);
        Some(dot(self.unit_row(i), self.unit_row(j)))
    }

    /// The `k` words most similar to `word` (itself excluded). `None` if unknown.
    pub fn nearest(&self, word: &str, k: usize) -> Option<Vec<Neighbor>> {
        let i = *self.ids.get(word)? as usize;
        Some(self.nearest_to(self.unit_row(i).to_vec(), k, &[i]))
    }

    /// Analogy "a is to b as c is to ?": the words nearest to b − a + c, using unit
    /// vectors (gensim's `most_similar(positive=[b, c], negative=[a])`).
    /// The three input words are excluded. `None` if any is unknown.
    pub fn analogy(&self, a: &str, b: &str, c: &str, k: usize) -> Option<Vec<Neighbor>> {
        let ids = [a, b, c].map(|w| self.ids.get(w).map(|&i| i as usize));
        // `[Option<usize>; 3]` → `Option<[usize; 3]>`: `None` if any word is unknown.
        let [ia, ib, ic] = [ids[0]?, ids[1]?, ids[2]?];
        let query: Vec<f32> = (0..self.dim)
            .map(|d| self.unit_row(ib)[d] - self.unit_row(ia)[d] + self.unit_row(ic)[d])
            .collect();
        Some(self.nearest_to(query, k, &[ia, ib, ic]))
    }

    /// Top `k` by cosine with `query` (any vector), skipping the ids in `exclude`.
    fn nearest_to(&self, mut query: Vec<f32>, k: usize, exclude: &[usize]) -> Vec<Neighbor> {
        let norm = dot(&query, &query).sqrt();
        if norm > 0.0 {
            query.iter_mut().for_each(|x| *x /= norm);
        }
        let mut scored: Vec<(usize, f32)> = (0..self.len())
            .filter(|i| !exclude.contains(i))
            .map(|i| (i, dot(&query, self.unit_row(i))))
            .collect();
        let k = k.min(scored.len());
        if k == 0 {
            return Vec::new();
        }
        // Partial sort: `select_nth_unstable_by` moves the k best to the front in
        // O(n) on average (like `numpy.argpartition`); only those k get fully sorted.
        // `total_cmp` orders floats totally (NaN included), so no `unwrap` is needed.
        let by_similarity = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1);
        scored.select_nth_unstable_by(k - 1, by_similarity);
        scored.truncate(k);
        scored.sort_unstable_by(by_similarity);
        scored
            .into_iter()
            .map(|(i, similarity)| Neighbor {
                word: self.words[i].clone(),
                similarity,
            })
            .collect()
    }

    /// Write the word2vec text format. Values use `{}`, which round-trips `f32` exactly.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        // `BufWriter` batches small writes into large ones (like Python's buffered files).
        let mut out = BufWriter::new(File::create(path)?);
        writeln!(out, "{} {}", self.len(), self.dim)?;
        for (word, row) in self.words.iter().zip(self.vectors.chunks_exact(self.dim)) {
            write!(out, "{word}")?;
            for x in row {
                write!(out, " {x}")?;
            }
            writeln!(out)?;
        }
        // Flush explicitly so a write error is reported here, not lost when dropped.
        out.flush()
    }

    /// Read the word2vec text format (as written by [`Embeddings::save`] or gensim).
    pub fn load(path: &Path) -> Result<Self, LoadError> {
        let reader = BufReader::new(File::open(path)?);
        let mut lines = reader.lines();
        let bad = |line: usize, message: String| LoadError::Format { line, message };

        // `.transpose()` turns `Option<Result<..>>` into `Result<Option<..>>`,
        // so `?` can handle the I/O error and we then handle "file is empty".
        let header = lines
            .next()
            .transpose()?
            .ok_or_else(|| bad(1, "empty file".into()))?;
        let (count, dim) = match header.split_whitespace().collect::<Vec<_>>()[..] {
            [n, d] => (
                n.parse::<usize>()
                    .map_err(|e| bad(1, format!("count: {e}")))?,
                d.parse::<usize>()
                    .map_err(|e| bad(1, format!("dim: {e}")))?,
            ),
            _ => return Err(bad(1, format!("expected '<count> <dim>', got {header:?}"))),
        };

        let mut words = Vec::with_capacity(count);
        let mut vectors = Vec::with_capacity(count * dim);
        for (i, line) in lines.enumerate() {
            let line_no = i + 2;
            let line = line?;
            let mut parts = line.split(' ');
            let word = parts
                .next()
                .filter(|w| !w.is_empty())
                .ok_or_else(|| bad(line_no, "missing word".into()))?;
            let before = vectors.len();
            for part in parts.filter(|p| !p.is_empty()) {
                let value = part
                    .parse::<f32>()
                    .map_err(|e| bad(line_no, format!("{part:?}: {e}")))?;
                vectors.push(value);
            }
            if vectors.len() - before != dim {
                return Err(bad(
                    line_no,
                    format!("{} values, expected {dim}", vectors.len() - before),
                ));
            }
            words.push(word.to_owned());
        }
        if words.len() != count {
            return Err(bad(
                1,
                format!("header says {count} words, file has {}", words.len()),
            ));
        }
        Self::new(words, dim, vectors).ok_or_else(|| bad(1, "dim must be > 0".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4 words in 2-D: "a" and "b" point the same way, "c" opposite, "d" sideways.
    fn toy() -> Embeddings {
        let words = ["a", "b", "c", "d"].map(String::from).to_vec();
        let vectors = vec![1.0, 0.0, 2.0, 0.1, -1.0, 0.0, 0.0, 1.0];
        Embeddings::new(words, 2, vectors).expect("shapes match")
    }

    #[test]
    fn nearest_orders_by_cosine_and_skips_self() {
        let e = toy();
        let n = e.nearest("a", 3).expect("known word");
        let order: Vec<&str> = n.iter().map(|x| x.word.as_str()).collect();
        assert_eq!(order, ["b", "d", "c"]);
        assert!((n[2].similarity + 1.0).abs() < 1e-6, "c is opposite to a");
        assert!(e.nearest("zzz", 3).is_none());
        assert_eq!(e.nearest("a", 99).expect("known").len(), 3);
    }

    #[test]
    fn analogy_excludes_inputs() {
        // b - a + d ≈ d (a ≈ b), but d is excluded, so the answer is the next best.
        let e = toy();
        let n = e.analogy("a", "b", "d", 1).expect("known words");
        assert_eq!(n.len(), 1);
        assert_ne!(n[0].word, "d");
    }

    #[test]
    fn save_then_load_is_exact() {
        let dir = std::env::temp_dir().join(format!("w2v-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("v.txt");
        let words = ["x", "y"].map(String::from).to_vec();
        // Values chosen to need many digits: exact round-trip is the point.
        let vectors = vec![0.1, -1.0e-7, 3.402_823_5e38, 1.0 / 3.0];
        let e = Embeddings::new(words, 2, vectors.clone()).expect("shapes");
        e.save(&path).expect("save");
        let back = Embeddings::load(&path).expect("load");
        assert_eq!(back.words(), e.words());
        assert_eq!(back.vector("y"), Some(&vectors[2..4]));
        assert_eq!(back.vector("x"), Some(&vectors[0..2]));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn load_reports_bad_lines() {
        let dir = std::env::temp_dir().join(format!("w2v-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let cases = [
            ("2 2\na 1 2\n", "header says 2"),
            ("1 2\na 1\n", "1 values, expected 2"),
            ("1 2\na 1 x\n", "\"x\""),
            ("two 2\n", "count"),
        ];
        for (i, (text, expect)) in cases.iter().enumerate() {
            let path = dir.join(format!("{i}.txt"));
            std::fs::write(&path, text).expect("write");
            let err = Embeddings::load(&path).expect_err("must fail").to_string();
            assert!(err.contains(expect), "{text:?} gave {err}");
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
