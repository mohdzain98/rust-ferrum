//! End-to-end tests of the `bm25` binary on a tiny corpus.
//!
//! Cargo builds the binary before integration tests and exposes its path
//! as `env!("CARGO_BIN_EXE_bm25")`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use ferrum_ir_bm25::run_file::{RunLine, RunMeta};

const CORPUS: &str = r#"{"id":"d1","title":"Cats","text":"the cat sat on the mat"}
{"id":"d2","title":"Dogs","text":"the dog sat"}
{"id":"d3","title":"","text":"a cat and a dog played"}
"#;
const QUERIES: &str = r#"{"id":"q1","text":"cat"}
{"id":"q2","text":"zebra"}
"#;

/// A fresh folder per test, so tests running in parallel do not collide.
fn temp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ferrum-cli-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write(dir: &Path, name: &str, contents: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, contents).expect("write file");
    path
}

fn bm25(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bm25"))
        .args(args)
        .output()
        .expect("run bm25 binary")
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("utf-8 temp path")
}

#[test]
fn search_writes_run_and_meta_files() {
    let dir = temp_dir("search");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let queries = write(&dir, "queries.jsonl", QUERIES);
    let out = dir.join("runs").join("rust-bm25.jsonl");

    let output = bm25(&[
        "search",
        "--corpus",
        path_str(&corpus),
        "--queries",
        path_str(&queries),
        "--out",
        path_str(&out),
        "--k",
        "5",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let lines: Vec<RunLine> = std::fs::read_to_string(&out)
        .expect("read run file")
        .lines()
        .map(|line| serde_json::from_str(line).expect("valid run line"))
        .collect();
    assert_eq!(lines.len(), 2, "one line per query, in order");
    assert_eq!(lines[0].query_id, "q1");
    let ranked: Vec<&str> = lines[0].hits.iter().map(|h| h.doc_id.as_str()).collect();
    assert_eq!(ranked.len(), 2, "only documents containing 'cat'");
    assert!(ranked.contains(&"d1") && ranked.contains(&"d3"));
    assert_eq!(lines[0].hits[0].rank, 1);
    assert!(lines[0].hits[0].score >= lines[0].hits[1].score);
    assert!(lines[1].hits.is_empty(), "unknown word gives no hits");

    let meta: RunMeta = serde_json::from_str(
        &std::fs::read_to_string(dir.join("runs").join("rust-bm25.meta.json")).expect("read meta"),
    )
    .expect("valid meta");
    assert_eq!(meta.system, "rust-bm25");
    assert_eq!(meta.tokenizer, "simple-v1");
    assert_eq!((meta.num_docs, meta.num_queries, meta.params.k), (3, 2, 5));
}

#[test]
fn tokenize_writes_id_and_tokens() {
    let dir = temp_dir("tokenize");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let out = dir.join("tokens.jsonl");
    let output = bm25(&[
        "tokenize",
        "--input",
        path_str(&corpus),
        "--out",
        path_str(&out),
    ]);
    assert!(output.status.success());

    let first = std::fs::read_to_string(&out).expect("read tokens");
    let first: serde_json::Value =
        serde_json::from_str(first.lines().next().expect("one line")).expect("json");
    assert_eq!(first["id"], "d1");
    assert_eq!(
        first["tokens"],
        serde_json::json!(["cats", "the", "cat", "sat", "on", "the", "mat"])
    );
}

#[test]
fn query_prints_ranked_titles() {
    let dir = temp_dir("query");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let output = bm25(&["query", "--corpus", path_str(&corpus), "dog"]);
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("d2") && stdout.contains("Dogs"), "{stdout}");
}

#[test]
fn exit_codes() {
    // Bad arguments → 2.
    assert_eq!(bm25(&["search"]).status.code(), Some(2));
    let dir = temp_dir("exit");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    assert_eq!(
        bm25(&["query", "--corpus", path_str(&corpus), "--b", "2", "cat"])
            .status
            .code(),
        Some(2)
    );
    // Runtime error (missing file) → 1.
    assert_eq!(
        bm25(&["query", "--corpus", "/definitely/missing.jsonl", "cat"])
            .status
            .code(),
        Some(1)
    );
}

#[test]
fn search_with_proximity_records_settings() {
    let dir = temp_dir("proximity");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let queries = write(&dir, "queries.jsonl", QUERIES);
    let out = dir.join("prox.jsonl");
    let output = bm25(&[
        "search",
        "--corpus",
        path_str(&corpus),
        "--queries",
        path_str(&queries),
        "--out",
        path_str(&out),
        "--proximity",
        "0.5",
        "--window",
        "3",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let meta: RunMeta = serde_json::from_str(
        &std::fs::read_to_string(dir.join("prox.meta.json")).expect("read meta"),
    )
    .expect("valid meta");
    assert_eq!(meta.system, "rust-bm25-proximity");
    let proximity = meta.params.proximity.expect("proximity settings recorded");
    assert_eq!(
        (proximity.alpha, proximity.window, proximity.candidates),
        (0.5, 3, 100)
    );
}

#[test]
fn plain_search_meta_has_no_proximity_key() {
    let dir = temp_dir("plain-meta");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let queries = write(&dir, "queries.jsonl", QUERIES);
    let out = dir.join("plain.jsonl");
    let args = [
        "search",
        "--corpus",
        path_str(&corpus),
        "--queries",
        path_str(&queries),
        "--out",
        path_str(&out),
    ];
    assert!(bm25(&args).status.success());
    let meta = std::fs::read_to_string(dir.join("plain.meta.json")).expect("read meta");
    assert!(!meta.contains("proximity"), "{meta}");
}

#[test]
fn bad_proximity_arguments_exit_2() {
    let dir = temp_dir("bad-proximity");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let corpus = path_str(&corpus);
    // Negative weight, zero window, and --window without --proximity.
    for extra in [
        &["--proximity", "-1"][..],
        &["--proximity", "1", "--window", "0"][..],
        &["--window", "3"][..],
    ] {
        let mut args = vec!["query", "--corpus", corpus];
        args.extend_from_slice(extra);
        args.push("cat");
        assert_eq!(bm25(&args).status.code(), Some(2), "args: {extra:?}");
    }
}

#[test]
fn search_records_variant_in_meta() {
    let dir = temp_dir("variant");
    let corpus = write(&dir, "corpus.jsonl", CORPUS);
    let queries = write(&dir, "queries.jsonl", QUERIES);
    for (variant, file) in [("okapi", "okapi.jsonl"), ("lucene", "lucene.jsonl")] {
        let out = dir.join(file);
        let args = [
            "search",
            "--corpus",
            path_str(&corpus),
            "--queries",
            path_str(&queries),
            "--out",
            path_str(&out),
            "--variant",
            variant,
        ];
        assert!(bm25(&args).status.success());
        let meta: RunMeta = serde_json::from_str(
            &std::fs::read_to_string(out.with_extension("meta.json")).expect("read meta"),
        )
        .expect("valid meta");
        assert_eq!(meta.params.variant, variant);
    }
    assert_eq!(
        bm25(&[
            "query",
            "--corpus",
            path_str(&corpus),
            "--variant",
            "bm42",
            "cat"
        ])
        .status
        .code(),
        Some(2)
    );
}
