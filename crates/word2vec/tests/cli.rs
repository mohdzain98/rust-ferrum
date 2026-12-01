//! End-to-end tests of the `word2vec` binary on a tiny corpus.
//!
//! Cargo builds the binary before integration tests and exposes its path
//! as `env!("CARGO_BIN_EXE_word2vec")`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ferrum_ir_word2vec::Embeddings;

/// A fresh folder per test, so tests running in parallel do not collide.
fn temp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrum-w2v-cli-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Two topics, 2,000 words each, written as one whitespace-separated file.
fn write_corpus(dir: &Path) -> PathBuf {
    let mut words = Vec::new();
    for topic in ["cat dog pet fur paw", "car road wheel fuel engine"] {
        for _ in 0..400 {
            words.push(topic);
        }
    }
    let path = dir.join("corpus.txt");
    std::fs::write(&path, words.join(" ")).expect("write corpus");
    path
}

fn word2vec(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_word2vec"))
        .args(args)
        .output()
        .expect("run word2vec binary")
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("utf-8 temp path")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Common small-model flags: fast enough for a test.
const SMALL: [&str; 10] = [
    "--min-count",
    "1",
    "--dim",
    "10",
    "--window",
    "2",
    "--epochs",
    "3",
    "--eval-pairs",
    "1000",
];

#[test]
fn vocab_prints_size_and_top_words() {
    let dir = temp_dir("vocab");
    let corpus = write_corpus(&dir);
    let output = word2vec(&["vocab", "--corpus", path_str(&corpus), "--min-count", "1"]);
    assert!(output.status.success(), "{output:?}");
    let text = stdout(&output);
    assert!(text.contains("words in vocabulary: 10"), "{text}");
    assert!(text.contains("tokens covered:      4000"), "{text}");
}

#[test]
fn train_writes_loadable_vectors_and_meta() {
    let dir = temp_dir("train");
    let corpus = write_corpus(&dir);
    let out = dir.join("vectors.txt");
    let mut args = vec![
        "train",
        "--corpus",
        path_str(&corpus),
        "--out",
        path_str(&out),
    ];
    args.extend(SMALL);
    let output = word2vec(&args);
    assert!(output.status.success(), "{output:?}");
    // One line per epoch on stdout.
    assert_eq!(stdout(&output).matches("epoch ").count(), 3);

    let vectors = Embeddings::load(&out).expect("vectors load");
    assert_eq!((vectors.len(), vectors.dim()), (10, 10));

    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("vectors.txt.meta.json")).expect("meta exists"),
    )
    .expect("meta is JSON");
    assert_eq!(meta["vocab_size"], 10);
    assert_eq!(meta["raw_words"], 4000);
    assert_eq!(meta["params"]["epochs"], 3);
    assert_eq!(meta["epochs"].as_array().expect("epoch list").len(), 3);
    assert!(meta["subwords"].is_null());
}

#[test]
fn same_seed_gives_identical_files() {
    let dir = temp_dir("seed");
    let corpus = write_corpus(&dir);
    let run = |name: &str| {
        let out = dir.join(name);
        let mut args = vec![
            "train",
            "--corpus",
            path_str(&corpus),
            "--out",
            path_str(&out),
        ];
        args.extend(SMALL);
        args.extend(["--seed", "7"]);
        assert!(word2vec(&args).status.success());
        std::fs::read_to_string(&out).expect("vectors written")
    };
    assert_eq!(run("a.txt"), run("b.txt"));
}

#[test]
fn neighbors_finds_same_topic_words() {
    let dir = temp_dir("neighbors");
    let corpus = write_corpus(&dir);
    let out = dir.join("vectors.txt");
    let mut args = vec![
        "train",
        "--corpus",
        path_str(&corpus),
        "--out",
        path_str(&out),
    ];
    args.extend(SMALL);
    // More epochs for a clear answer. Find the flag rather than counting positions;
    // `position` returns the index of the first match, like Python's `list.index`.
    let epochs = args
        .iter()
        .position(|a| *a == "--epochs")
        .expect("flag present");
    args[epochs + 1] = "20";
    assert!(word2vec(&args).status.success());

    let output = word2vec(&[
        "neighbors",
        "--vectors",
        path_str(&out),
        "--word",
        "cat",
        "--k",
        "4",
    ]);
    assert!(output.status.success(), "{output:?}");
    let text = stdout(&output);
    // The 4 nearest words to "cat" should be the rest of its own topic.
    let listed: Vec<&str> = text
        .lines()
        .skip(1)
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    let mut sorted = listed.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, ["dog", "fur", "paw", "pet"], "{text}");

    let unknown = word2vec(&["neighbors", "--vectors", path_str(&out), "--word", "zebra"]);
    assert!(stdout(&unknown).contains("(not in vocabulary)"));
}

#[test]
fn subwords_save_vectors_for_extra_unseen_words() {
    let dir = temp_dir("subwords");
    let corpus = write_corpus(&dir);
    let extra = dir.join("extra.txt");
    // "cats" and "roads" are unseen; "cat" is in the vocabulary and must not repeat.
    std::fs::write(&extra, "cats\ncat\nroads\ncats\n").expect("write extra");
    let out = dir.join("vectors.txt");
    let mut args = vec![
        "train",
        "--corpus",
        path_str(&corpus),
        "--out",
        path_str(&out),
    ];
    args.extend(SMALL);
    args.extend([
        "--subwords",
        "--buckets",
        "5000",
        "--extra-words",
        path_str(&extra),
    ]);
    let output = word2vec(&args);
    assert!(output.status.success(), "{output:?}");

    let vectors = Embeddings::load(&out).expect("vectors load");
    assert_eq!(vectors.len(), 12, "10 vocabulary words + 2 unseen");
    assert_eq!(&vectors.words()[10..], ["cats", "roads"]);
    // An unseen word built from n-grams sits closer to its own spelling relative.
    let near = vectors.similarity("cats", "cat").expect("both present");
    let far = vectors.similarity("cats", "road").expect("both present");
    assert!(near > far, "cats~cat {near} vs cats~road {far}");

    let meta = std::fs::read_to_string(dir.join("vectors.txt.meta.json")).expect("meta");
    let meta: serde_json::Value = serde_json::from_str(&meta).expect("JSON");
    assert_eq!(meta["extra_words"], 2);
    assert_eq!(meta["subwords"]["buckets"], 5000);
}

#[test]
fn extra_words_require_subwords() {
    let dir = temp_dir("extra-needs-subwords");
    let corpus = write_corpus(&dir);
    let output = word2vec(&[
        "train",
        "--corpus",
        path_str(&corpus),
        "--extra-words",
        "x.txt",
    ]);
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(err.contains("--subwords"), "{err}");
}

#[test]
fn missing_corpus_is_a_clear_error() {
    let output = word2vec(&["train", "--corpus", "/no/such/file.txt"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("reading /no/such/file.txt"));
}

#[test]
fn saved_model_reproduces_training_vectors_including_unseen_words() {
    let dir = temp_dir("save-model");
    let corpus = write_corpus(&dir);
    let extra = dir.join("extra.txt");
    std::fs::write(&extra, "cats\nroads\n").expect("write extra");
    let (at_train, model, later) = (
        dir.join("train.txt"),
        dir.join("model.bin"),
        dir.join("later.txt"),
    );
    let mut args = vec![
        "train",
        "--corpus",
        path_str(&corpus),
        "--out",
        path_str(&at_train),
    ];
    args.extend(SMALL);
    args.extend([
        "--subwords",
        "--buckets",
        "5000",
        "--extra-words",
        path_str(&extra),
    ]);
    args.extend(["--save-model", path_str(&model)]);
    assert!(word2vec(&args).status.success());

    let output = word2vec(&[
        "vectors",
        "--model",
        path_str(&model),
        "--words",
        path_str(&extra),
        "--out",
        path_str(&later),
    ]);
    assert!(output.status.success(), "{output:?}");
    let read = |p: &Path| std::fs::read_to_string(p).expect("vectors written");
    assert_eq!(
        read(&later),
        read(&at_train),
        "model file must give identical vectors"
    );
}

#[test]
fn plain_saved_model_gives_vocabulary_vectors() {
    let dir = temp_dir("save-plain");
    let corpus = write_corpus(&dir);
    let (at_train, model, later) = (
        dir.join("train.txt"),
        dir.join("model.bin"),
        dir.join("later.txt"),
    );
    let mut args = vec![
        "train",
        "--corpus",
        path_str(&corpus),
        "--out",
        path_str(&at_train),
    ];
    args.extend(SMALL);
    args.extend(["--save-model", path_str(&model)]);
    assert!(word2vec(&args).status.success());
    let output = word2vec(&[
        "vectors",
        "--model",
        path_str(&model),
        "--out",
        path_str(&later),
    ]);
    assert!(output.status.success(), "{output:?}");
    let read = |p: &Path| std::fs::read_to_string(p).expect("vectors written");
    assert_eq!(read(&later), read(&at_train));
}
