//! Saving and loading a whole trained model, so it can be used later without retraining.
//!
//! The vector file ([`crate::embeddings`]) holds only final word vectors. A model
//! file also holds the vocabulary with counts, the output matrix and, for the
//! subword model, the 2M n-gram rows: those are what turn a *new* unseen word into a
//! vector. Format: `docs/formats.md` §8, binary and little-endian, written by hand:
//!
//! ```text
//! "FW2V" | version u32 | kind u8 | dim u32 | vocab u32 | [min_n max_n buckets u32]
//! | per word: len u32, bytes, count u64 | input f32… | output f32…
//! ```
//!
//! Python comparison: like writing with `struct.pack("<I", n)` and `array.tofile`.
//! Rust's `u32::to_le_bytes` / `from_le_bytes` turn numbers into exactly 4 bytes
//! in little-endian order and back, so the file is the same on every machine.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::model::Model;
use crate::subword::{SubwordModel, SubwordParams};
use crate::vocab::Vocab;

const MAGIC: &[u8; 4] = b"FW2V";
const VERSION: u32 = 1;
const KIND_PLAIN: u8 = 0;
const KIND_SUBWORD: u8 = 1;

/// A model loaded from disk: plain word2vec or the subword twist.
///
/// An enum whose variants carry data. Python would use two classes or a tagged
/// dict; in Rust a `match` must handle both variants, so neither can be forgotten.
#[derive(Debug, Clone)]
pub enum SavedModel {
    Plain(Model),
    Subword(SubwordModel),
}

/// Write `vocab` and `model` to `path`.
pub fn save(path: &Path, vocab: &Vocab, model: &SavedModel) -> io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    // Borrow the two matrices and the shape fields from whichever variant we have.
    let (kind, dim, input, output) = match model {
        SavedModel::Plain(m) => (KIND_PLAIN, m.dim(), m.input_matrix(), m.output_matrix()),
        SavedModel::Subword(m) => (KIND_SUBWORD, m.dim(), m.input_matrix(), m.output_matrix()),
    };
    out.write_all(&[kind])?;
    write_u32(&mut out, dim)?;
    write_u32(&mut out, vocab.len())?;
    if let SavedModel::Subword(m) = model {
        let p = m.params();
        write_u32(&mut out, p.min_n)?;
        write_u32(&mut out, p.max_n)?;
        out.write_all(&p.buckets.to_le_bytes())?;
    }
    for id in 0..vocab.len() as u32 {
        let word = vocab.word(id).as_bytes();
        write_u32(&mut out, word.len())?;
        out.write_all(word)?;
        out.write_all(&vocab.count(id).to_le_bytes())?;
    }
    for matrix in [input, output] {
        for x in matrix {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()
}

/// Read a model written by [`save`]. Errors say which part of the file is wrong.
pub fn load(path: &Path) -> io::Result<(Vocab, SavedModel)> {
    let mut input = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 4];
    input.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(invalid(
            "not a ferrum word2vec model file (bad magic bytes)",
        ));
    }
    let version = read_u32(&mut input)?;
    if version != VERSION {
        return Err(invalid(&format!(
            "model format version {version}, expected {VERSION}"
        )));
    }
    let kind = read_bytes::<1>(&mut input)?[0];
    let dim = read_u32(&mut input)? as usize;
    let vocab_len = read_u32(&mut input)? as usize;
    let params = match kind {
        KIND_PLAIN => None,
        KIND_SUBWORD => Some(SubwordParams {
            min_n: read_u32(&mut input)? as usize,
            max_n: read_u32(&mut input)? as usize,
            buckets: read_u32(&mut input)?,
        }),
        other => return Err(invalid(&format!("unknown model kind {other}"))),
    };

    let mut entries = Vec::with_capacity(vocab_len);
    for _ in 0..vocab_len {
        let len = read_u32(&mut input)? as usize;
        let mut bytes = vec![0u8; len];
        input.read_exact(&mut bytes)?;
        let word = String::from_utf8(bytes).map_err(|_| invalid("a word is not valid UTF-8"))?;
        let count = u64::from_le_bytes(read_bytes::<8>(&mut input)?);
        entries.push((word, count));
    }
    let vocab = Vocab::from_counts(entries).ok_or_else(|| invalid("a word appears twice"))?;

    let buckets = params.map_or(0, |p| p.buckets as usize);
    let input_rows = read_f32s(&mut input, (vocab_len + buckets) * dim)?;
    let output_rows = read_f32s(&mut input, vocab_len * dim)?;
    // Anything left over means the header and the data disagree.
    if input.read(&mut [0u8; 1])? != 0 {
        return Err(invalid("extra bytes after the output matrix"));
    }
    let bad_shape = || invalid("matrix sizes do not match the header");
    let model = match params {
        None => SavedModel::Plain(
            Model::from_parts(dim, input_rows, output_rows).ok_or_else(bad_shape)?,
        ),
        Some(p) => SavedModel::Subword(
            SubwordModel::from_parts(&vocab, dim, p, input_rows, output_rows)
                .ok_or_else(bad_shape)?,
        ),
    };
    Ok((vocab, model))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_owned())
}

fn write_u32(out: &mut impl Write, value: usize) -> io::Result<()> {
    let value = u32::try_from(value).map_err(|_| invalid("value too large for u32"))?;
    out.write_all(&value.to_le_bytes())
}

/// Read exactly `N` bytes. `N` is a const generic, so the result is a fixed-size
/// array `[u8; N]` that `u32::from_le_bytes` (N = 4) or `u64::...` (N = 8) accepts.
fn read_bytes<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0u8; N];
    input.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_u32(input: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(read_bytes::<4>(input)?))
}

/// Read `count` little-endian f32 values in large blocks.
fn read_f32s(input: &mut impl Read, count: usize) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    input.read_exact(&mut bytes)?;
    // `as_chunks::<4>()` views the bytes as `[u8; 4]` arrays (plus a remainder,
    // empty here since the length is a multiple of 4); each becomes one f32.
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::train::{SkipGram, TrainParams, sentences, train_model};

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("w2v-model-{}-{name}", std::process::id()))
    }

    fn corpus() -> (Vec<&'static str>, Vocab) {
        let tokens: Vec<&str> = "cat dog pet car road wheel"
            .split(' ')
            .cycle()
            .take(600)
            .collect();
        let vocab = Vocab::build(tokens.iter().copied(), 1);
        (tokens, vocab)
    }

    #[test]
    fn plain_model_round_trips_exactly() {
        let (_, vocab) = corpus();
        let model = Model::new(vocab.len(), 8, &mut Rng::new(1));
        let path = temp("plain.bin");
        save(&path, &vocab, &SavedModel::Plain(model.clone())).expect("save");
        let (v2, loaded) = load(&path).expect("load");
        assert_eq!(v2.words(), vocab.words());
        let SavedModel::Plain(m2) = loaded else {
            panic!("expected a plain model")
        };
        assert_eq!(m2.input_matrix(), model.input_matrix());
        assert_eq!(m2.output_matrix(), model.output_matrix());
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn subword_model_round_trips_and_keeps_unseen_word_vectors() {
        let (tokens, vocab) = corpus();
        let params = SubwordParams {
            min_n: 3,
            max_n: 4,
            buckets: 500,
        };
        let mut rng = Rng::new(2);
        let m = SubwordModel::new(&vocab, 8, params, &mut rng);
        let (sents, raw) = sentences(&tokens, &vocab);
        let train = TrainParams {
            dim: 8,
            window: 2,
            epochs: 2,
            eval_pairs: 0,
            sample: 0.0,
            ..TrainParams::default()
        };
        let trained = train_model(m, rng, &vocab, &sents, raw, &train, |_| {}).expect("trains");

        let path = temp("subword.bin");
        save(&path, &vocab, &SavedModel::Subword(trained.clone())).expect("save");
        let (_, loaded) = load(&path).expect("load");
        let SavedModel::Subword(m2) = loaded else {
            panic!("expected a subword model")
        };
        assert_eq!(SkipGram::dim(&m2), 8);
        assert_eq!(m2.params(), params);
        assert_eq!(m2.vocab_matrix(), trained.vocab_matrix());
        // The point of saving the model: a new word, never listed before, gets
        // exactly the vector the original model would have given it.
        assert_eq!(m2.unseen_vector("cats"), trained.unseen_vector("cats"));
        std::fs::remove_file(path).expect("cleanup");
    }

    #[test]
    fn rejects_bad_and_truncated_files() {
        let path = temp("bad.bin");
        std::fs::write(&path, b"NOPE....").expect("write");
        assert!(load(&path).unwrap_err().to_string().contains("bad magic"));

        let (_, vocab) = corpus();
        let model = Model::new(vocab.len(), 4, &mut Rng::new(3));
        save(&path, &vocab, &SavedModel::Plain(model)).expect("save");
        let full = std::fs::read(&path).expect("read");
        std::fs::write(&path, &full[..full.len() - 3]).expect("truncate");
        assert_eq!(
            load(&path).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        let mut longer = full.clone();
        longer.push(0);
        std::fs::write(&path, longer).expect("extend");
        assert!(load(&path).unwrap_err().to_string().contains("extra bytes"));
        std::fs::remove_file(path).expect("cleanup");
    }
}
