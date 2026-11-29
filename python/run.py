"""One command to build, run and evaluate BM25 (Rust and rank_bm25) on SciFact.

Steps: prepare data if missing, build the Rust CLI in release mode, check
tokenizer parity, run both systems (plus one proximity run per --alphas value),
compare scores, then write results, per-query, significance and env files.
"""

import argparse
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from baseline import run_baseline
from evaluate import compare_runs, score_runs, significance, tokenizer_parity
from ferrum import env
from ferrum.files import DATA_DIR, EXPERIMENTS_DIR, REPO_ROOT, write_json
from prepare_data import prepare

RUST_BINARY = REPO_ROOT / "target" / "release" / "bm25"


def step(message: str) -> None:
    """Print a progress heading to stderr."""
    print(f"\n==> {message}", file=sys.stderr)


def cargo(*args: str) -> None:
    """Run a cargo command from the repo root; raises if it fails."""
    subprocess.run(["cargo", *args], cwd=REPO_ROOT, check=True)


def rust(*args: str) -> None:
    """Run the release bm25 binary; raises if it fails."""
    subprocess.run([str(RUST_BINARY), *args], cwd=REPO_ROOT, check=True)


def check_parity(dataset: Path, queries: Path, run_dir: Path) -> None:
    """Tokenize corpus and queries in Rust and stop if Python disagrees on any row."""
    for name, source in [("corpus", dataset / "corpus.jsonl"), ("queries", queries)]:
        tokens = run_dir / f"tokens.{name}.jsonl"
        rust("tokenize", "--input", str(source), "--out", str(tokens))
        mismatches = tokenizer_parity(tokens, source)
        if mismatches:
            sys.exit(
                f"tokenizer parity failed on {len(mismatches)} {name} rows, e.g. {mismatches[0]}"
            )
        print(f"tokenizer parity ok: {name}", file=sys.stderr)


def print_table(rows: list[dict]) -> None:
    """Print results as a Markdown table on stdout."""
    columns = list(rows[0])
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(str(row[c]) for c in columns) + " |")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="bm25-baseline", help="experiments/<name>/ output folder")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument(
        "--alphas", type=float, nargs="*", default=[], help="proximity weights to run"
    )
    parser.add_argument("--window", type=int, default=5, help="proximity window, in tokens")
    args = parser.parse_args()

    dataset = DATA_DIR / "scifact"
    queries = dataset / f"queries.{args.split}.jsonl"
    qrels = dataset / f"qrels.{args.split}.tsv"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = DATA_DIR / "runs" / run_id
    out_dir = EXPERIMENTS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    environment = env.capture(REPO_ROOT)  # before any output is written

    if not (dataset / "manifest.json").exists():
        step("preparing SciFact")
        prepare()

    step("building Rust (release)")
    cargo("build", "--release", "-p", "ferrum-ir-bm25")

    step("checking tokenizer parity")
    check_parity(dataset, queries, run_dir)

    step("running Rust BM25")
    rust_run = run_dir / "rust-bm25.jsonl"
    rust(
        "search",
        "--corpus",
        str(dataset / "corpus.jsonl"),
        "--queries",
        str(queries),
        "--out",
        str(rust_run),
        "--k",
        str(args.k),
    )

    proximity_runs = []
    for alpha in args.alphas:
        system = f"rust-bm25-prox-a{alpha:g}"
        step(f"running Rust BM25 + proximity (alpha={alpha:g}, window={args.window})")
        proximity_runs.append(run_dir / f"{system}.jsonl")
        rust(
            "search",
            "--corpus",
            str(dataset / "corpus.jsonl"),
            "--queries",
            str(queries),
            "--out",
            str(proximity_runs[-1]),
            "--k",
            str(args.k),
            "--proximity",
            f"{alpha:g}",
            "--window",
            str(args.window),
            "--system",
            system,
        )

    step("running rank_bm25 baseline")
    py_run = run_baseline(
        dataset / "corpus.jsonl", queries, run_dir / "py-rank-bm25.jsonl", k=args.k
    )

    step("comparing scores")
    check = compare_runs(rust_run, py_run)
    write_json(out_dir / "score_check.json", check)
    print(check, file=sys.stderr)

    step("evaluating")
    rows = score_runs([rust_run, py_run, *proximity_runs], qrels, out_dir, args.split, run_id)
    sig_rows = significance(out_dir / "per_query.csv", "rust-bm25", out_dir / "significance.csv")
    write_json(out_dir / "env.json", environment)

    out_rel, runs_rel = out_dir.relative_to(REPO_ROOT), run_dir.relative_to(REPO_ROOT)
    print(f"\nresults written to {out_rel}/ (runs in {runs_rel}/)\n")
    print_table(rows)
    if sig_rows:
        print("\nversus rust-bm25 (paired randomization test, 10,000 permutations):\n")
        print_table(sig_rows)
        best = max(rows[2:], key=lambda row: row["ndcg@10"])
        print(f"\nbest proximity run by nDCG@10 on {args.split}: {best['system']}")


if __name__ == "__main__":
    main()
