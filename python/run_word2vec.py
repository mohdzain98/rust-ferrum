"""Train our Rust word2vec and the gensim reference on text8 for several seeds, then score both.

Steps: prepare data if missing, build the Rust CLI in release mode, train each
system once per seed (sequentially, single thread), score every vector file with
evaluate_vectors.py, and write results.csv, summary.csv, runs.json and env.json
into experiments/<name>/.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from evaluate_vectors import evaluate
from ferrum import env
from ferrum.files import DATA_DIR, EXPERIMENTS_DIR, REPO_ROOT, write_csv, write_json
from prepare_word2vec import prepare

RUST_BINARY = REPO_ROOT / "target" / "release" / "word2vec"
VECTORS_DIR = DATA_DIR / "word2vec" / "vectors"
SYSTEMS = ("ours", "gensim")


def step(message: str) -> None:
    """Print a progress heading to stderr."""
    print(f"\n==> {message}", file=sys.stderr, flush=True)


def train_one(system: str, corpus: Path, out: Path, seed: int, epochs: int) -> None:
    """Train one system for one seed; raises if the trainer fails.

    The frozen evaluation loss of ours is turned off so timed work matches gensim's.
    """
    if system == "ours":
        cmd = [str(RUST_BINARY), "train", "--corpus", str(corpus), "--out", str(out)]
        cmd += ["--seed", str(seed), "--epochs", str(epochs), "--eval-pairs", "0"]
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    else:
        cmd = [sys.executable, "word2vec_gensim.py", "--corpus", str(corpus), "--out", str(out)]
        cmd += ["--seed", str(seed), "--epochs", str(epochs)]
        subprocess.run(
            cmd, cwd=REPO_ROOT / "python", check=True, env={**os.environ, "PYTHONHASHSEED": "0"}
        )


def row(system: str, seed: int, scores: dict, meta: dict) -> dict:
    """One results.csv row: quality scores plus timings."""
    a = scores["analogies"]
    return {
        "system": system,
        "seed": seed,
        "wordsim353_rho": round(scores["wordsim353"]["spearman"], 4),
        "simlex999_rho": round(scores["simlex999"]["spearman"], 4),
        "rw_rho": round(scores["rw"]["spearman"], 4),
        "rw_covered": scores["rw"]["covered"],
        "analogy_acc": round(a["accuracy"], 4),
        "analogy_semantic": round(a["semantic"], 4),
        "analogy_syntactic": round(a["syntactic"], 4),
        "analogy_answered": a["answered"],
        "vocab_size": scores["vocab_size"],
        "vocab_seconds": round(meta["vocab_seconds"], 2),
        "train_seconds": round(meta["train_seconds"], 1),
        "words_per_second": round(
            meta["raw_words"] * meta["params"]["epochs"] / meta["train_seconds"]
        ),
    }


def summarise(rows: list[dict]) -> list[dict]:
    """Mean, min and max over seeds of each numeric column, per system."""
    metrics = ["wordsim353_rho", "simlex999_rho", "rw_rho", "analogy_acc", "analogy_semantic"]
    metrics += ["analogy_syntactic", "train_seconds", "words_per_second"]
    out = []
    for system in SYSTEMS:
        mine = [r for r in rows if r["system"] == system]
        if not mine:
            continue
        summary: dict = {"system": system, "seeds": len(mine)}
        for m in metrics:
            values = [r[m] for r in mine]
            summary[f"{m}_mean"] = round(statistics.fmean(values), 4)
            summary[f"{m}_min"] = min(values)
            summary[f"{m}_max"] = max(values)
        out.append(summary)
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--name", default="word2vec-baseline", help="experiments/<name>/ output folder"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=SYSTEMS)
    parser.add_argument(
        "--reuse", action="store_true", help="skip training when vectors and meta exist"
    )
    args = parser.parse_args()

    corpus = DATA_DIR / "word2vec" / "text8.txt"
    if not corpus.exists():
        step("preparing data")
        prepare()
    step("building the Rust CLI (release)")
    subprocess.run(
        ["cargo", "build", "--release", "-p", "ferrum-ir-word2vec"], cwd=REPO_ROOT, check=True
    )

    started = datetime.now(UTC).isoformat(timespec="seconds")
    runs = []
    for seed in args.seeds:
        for system in args.systems:
            out = VECTORS_DIR / f"{system}-seed{seed}.txt"
            meta_path = Path(f"{out}.meta.json")
            if args.reuse and out.exists() and meta_path.exists():
                step(f"{system} seed {seed}: reusing {out.name}")
            else:
                step(f"{system} seed {seed}: training")
                train_one(system, corpus, out, seed, args.epochs)
            runs.append((system, seed, out, json.loads(meta_path.read_text(encoding="utf-8"))))

    step("scoring")
    rows, details = [], []
    for system, seed, out, meta in runs:
        scores = evaluate(out)
        rows.append(row(system, seed, scores, meta))
        details.append({"system": system, "seed": seed, "scores": scores, "meta": meta})
        print(rows[-1], file=sys.stderr)

    folder = EXPERIMENTS_DIR / args.name
    write_csv(folder / "results.csv", rows)
    write_csv(folder / "summary.csv", summarise(rows))
    write_json(folder / "runs.json", details)
    write_json(
        folder / "env.json", {**env.capture(REPO_ROOT), "started": started, "corpus": str(corpus)}
    )
    step(f"wrote {folder}")


if __name__ == "__main__":
    main()
