"""Train our Rust word2vec (plain or n-gram) and the gensim references on text8, then score them.

Steps: prepare data if missing, build the Rust CLI in release mode, train each
system once per seed (sequentially, single thread), score every vector file with
evaluate_vectors.py, and write results.csv, summary.csv, runs.json and env.json into
experiments/<name>/. --corpus heldout trains without the held-out words (twist test).
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from evaluate_vectors import EVAL_DIR, PAIR_SETS, evaluate, read_pairs
from ferrum import env
from ferrum.files import DATA_DIR, EXPERIMENTS_DIR, REPO_ROOT, write_csv, write_json
from prepare_word2vec import prepare

RUST_BINARY = REPO_ROOT / "target" / "release" / "word2vec"
W2V_DIR = DATA_DIR / "word2vec"
VECTORS_DIR = W2V_DIR / "vectors"
SYSTEMS = ("ours", "gensim", "ours-subword", "gensim-fasttext")
SUBWORD_SYSTEMS = ("ours-subword", "gensim-fasttext")
CORPORA = {"text8": W2V_DIR / "text8.txt", "heldout": W2V_DIR / "text8.heldout.txt"}
EVAL_WORDS = W2V_DIR / "eval_words.txt"


def step(message: str) -> None:
    """Print a progress heading to stderr."""
    print(f"\n==> {message}", file=sys.stderr, flush=True)


def write_eval_words() -> Path:
    """Write every word of the similarity sets, one per line; n-gram systems save these."""
    words = sorted(
        {
            w
            for name in PAIR_SETS
            for a, b, _ in read_pairs(EVAL_DIR / f"{name}.tsv")
            for w in (a, b)
        }
    )
    EVAL_WORDS.write_text("\n".join(words) + "\n", encoding="utf-8")
    return EVAL_WORDS


def train_one(system: str, corpus: Path, out: Path, seed: int, epochs: int) -> None:
    """Train one system for one seed; raises if the trainer fails.

    The frozen evaluation loss of ours is turned off so timed work matches gensim's.
    """
    if system.startswith("ours"):
        cmd = [str(RUST_BINARY), "train", "--corpus", str(corpus), "--out", str(out)]
        cmd += ["--seed", str(seed), "--epochs", str(epochs), "--eval-pairs", "0"]
        if system == "ours-subword":
            cmd += ["--subwords", "--extra-words", str(write_eval_words())]
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    else:
        cmd = [sys.executable, "word2vec_gensim.py", "--corpus", str(corpus), "--out", str(out)]
        cmd += ["--seed", str(seed), "--epochs", str(epochs)]
        if system == "gensim-fasttext":
            cmd += ["--fasttext", "--extra-words", str(write_eval_words())]
        subprocess.run(
            cmd, cwd=REPO_ROOT / "python", check=True, env={**os.environ, "PYTHONHASHSEED": "0"}
        )


def rho(scores: dict, key: str) -> float | None:
    """Spearman rho of one pair set, rounded, or None if absent."""
    value = scores.get(key, {}).get("spearman")
    return None if value is None else round(value, 4)


def row(system: str, seed: int, scores: dict, meta: dict) -> dict:
    """One results.csv row: quality scores (held-out ones when present) plus timings."""
    out: dict = {"system": system, "seed": seed}
    for name in PAIR_SETS:
        out[f"{name}_rho"] = rho(scores, name)
        out[f"{name}_scored"] = scores[name]["scored"]
    for name in ("wordsim353", "simlex999"):
        held = scores.get(f"{name}_heldout")
        if held:
            out[f"{name}_heldout_rho"] = rho(scores, f"{name}_heldout")
            out[f"{name}_heldout_scored"] = held["scored"]
            ci = held.get("ci95")
            out[f"{name}_heldout_ci95"] = f"{ci[0]:.3f}..{ci[1]:.3f}" if ci else None
            out[f"{name}_seen_rho"] = rho(scores, f"{name}_seen")
    a = scores["analogies"]
    out.update(
        analogy_acc=round(a["accuracy"], 4),
        analogy_semantic=round(a["semantic"], 4),
        analogy_syntactic=round(a["syntactic"], 4),
        analogy_answered=a["answered"],
        vocab_size=meta["vocab_size"],
        vocab_seconds=round(meta["vocab_seconds"], 2),
        train_seconds=round(meta["train_seconds"], 1),
        words_per_second=round(
            meta["raw_words"] * meta["params"]["epochs"] / meta["train_seconds"]
        ),
    )
    return out


def summarise(rows: list[dict]) -> list[dict]:
    """Mean, min and max over seeds of each numeric quality/time column, per system.

    Every system gets the same columns (empty where it has no values, e.g. held-out
    rho for plain systems), so the CSV has one header for all rows.
    """
    skip = {"system", "seed", "vocab_size", "analogy_answered"}
    keys = [
        k
        for k in dict.fromkeys(k for r in rows for k in r)
        if k not in skip
        and not k.endswith("_scored")
        and any(isinstance(r.get(k), int | float) for r in rows)
    ]
    out = []
    for system in dict.fromkeys(r["system"] for r in rows):
        mine = [r for r in rows if r["system"] == system]
        summary: dict = {"system": system, "seeds": len(mine)}
        for key in keys:
            values = [r[key] for r in mine if isinstance(r.get(key), int | float)]
            summary[f"{key}_mean"] = round(statistics.fmean(values), 4) if values else None
            summary[f"{key}_min"] = min(values) if values else None
            summary[f"{key}_max"] = max(values) if values else None
        out.append(summary)
    return out


def vector_path(system: str, corpus: str, seed: int) -> Path:
    """Vector file name; text8 runs keep the M6 names (ours-seed1.txt) for --reuse."""
    tag = "" if corpus == "text8" else f"-{corpus}"
    return VECTORS_DIR / f"{system}{tag}-seed{seed}.txt"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="word2vec-baseline", help="experiments/<name>/ folder")
    parser.add_argument("--corpus", default="text8", choices=sorted(CORPORA))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--systems", nargs="+", default=["ours", "gensim"], choices=SYSTEMS)
    parser.add_argument("--reuse", action="store_true", help="skip training when files exist")
    args = parser.parse_args()

    corpus = CORPORA[args.corpus]
    if not corpus.exists():
        step("preparing data")
        prepare()
    heldout = None
    if args.corpus == "heldout":
        heldout = set((W2V_DIR / "heldout.txt").read_text(encoding="utf-8").split())
    step("building the Rust CLI (release)")
    subprocess.run(
        ["cargo", "build", "--release", "-p", "ferrum-ir-word2vec"], cwd=REPO_ROOT, check=True
    )

    started = datetime.now(UTC).isoformat(timespec="seconds")
    runs = []
    for seed in args.seeds:
        for system in args.systems:
            out = vector_path(system, args.corpus, seed)
            meta_path = Path(f"{out}.meta.json")
            if args.reuse and out.exists() and meta_path.exists():
                step(f"{system} seed {seed}: reusing {out.name}")
            else:
                step(f"{system} seed {seed}: training on {corpus.name}")
                train_one(system, corpus, out, seed, args.epochs)
            runs.append((system, seed, out, json.loads(meta_path.read_text(encoding="utf-8"))))

    step("scoring")
    rows, details = [], []
    for system, seed, out, meta in runs:
        # Plain systems on the held-out corpus are also scored with the trivial
        # fallback (unknown word = mean vector): the bar the n-gram twist must clear.
        variants = [(system, None)]
        if heldout is not None and system not in SUBWORD_SYSTEMS:
            variants.append((f"{system}+mean", "mean"))
        for name, fallback in variants:
            scores = evaluate(
                out, trained_rows=meta["vocab_size"], heldout=heldout, fallback=fallback
            )
            rows.append(row(name, seed, scores, meta))
            details.append({"system": name, "seed": seed, "scores": scores, "meta": meta})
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
