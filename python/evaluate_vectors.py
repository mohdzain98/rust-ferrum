"""Score a word-vector file on word similarity and analogies, the same way for every system.

Similarity: Spearman rho between human scores and cosine similarity, on covered pairs,
or on all pairs with a mean-vector fallback. Optional held-out split: pairs with and
without a word removed from training, with bootstrap intervals. Analogies: gensim's
evaluate_word_analogies on the Google set. Used by run_word2vec.py.
"""

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors
from scipy.stats import spearmanr

from ferrum.files import DATA_DIR

EVAL_DIR = DATA_DIR / "word2vec" / "eval"
PAIR_SETS = ("wordsim353", "simlex999", "rw")
HELDOUT_SETS = ("wordsim353", "simlex999")  # RW has only 26 pairs with a held-out word
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 0

Pairs = list[tuple[str, str, float]]
Lookup = Callable[[str], np.ndarray | None]


def read_pairs(path: Path) -> Pairs:
    """Read a word1/word2/score TSV written by prepare_word2vec.py."""
    with path.open(encoding="utf-8") as f:
        return [
            (r["word1"], r["word2"], float(r["score"])) for r in csv.DictReader(f, delimiter="\t")
        ]


def make_lookup(kv: KeyedVectors, fallback: str | None) -> Lookup:
    """Return word -> vector; with fallback="mean", unknown words get the mean vector."""
    mean = kv.vectors.mean(axis=0) if fallback == "mean" else None

    def lookup(word: str) -> np.ndarray | None:
        if word in kv.key_to_index:
            return kv.get_vector(word)
        return mean

    return lookup


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity; 0 when either vector is all zeros."""
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm else 0.0


def bootstrap_interval(human: list[float], model: list[float]) -> tuple[float, float]:
    """95% percentile interval of Spearman rho, resampling pairs with a fixed seed."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    h, m = np.asarray(human), np.asarray(model)
    rhos = []
    for _ in range(BOOTSTRAP_ROUNDS):
        idx = rng.integers(0, len(h), len(h))
        rhos.append(spearmanr(h[idx], m[idx]).statistic)
    low, high = np.nanpercentile(rhos, [2.5, 97.5])
    return float(low), float(high)


def pair_scores(lookup: Lookup, kv: KeyedVectors, pairs: Pairs, interval: bool = False) -> dict:
    """Spearman rho over pairs whose words both get a vector from lookup.

    "covered" counts pairs where both words have their own vector (no fallback).
    """
    scored = [(a, b, s, lookup(a), lookup(b)) for a, b, s in pairs]
    scored = [(a, b, s, va, vb) for a, b, s, va, vb in scored if va is not None and vb is not None]
    human = [s for _, _, s, _, _ in scored]
    model = [cosine(va, vb) for _, _, _, va, vb in scored]
    rho = spearmanr(human, model).statistic if len(scored) > 2 else None
    result = {
        "spearman": None if rho is None else float(rho),
        "pairs": len(pairs),
        "scored": len(scored),
        "covered": sum(a in kv.key_to_index and b in kv.key_to_index for a, b, _ in pairs),
    }
    if interval and rho is not None:
        result["ci95"] = bootstrap_interval(human, model)
    return result


def analogy_scores(kv: KeyedVectors, path: Path, restrict_vocab: int) -> dict:
    """Accuracy on the Google analogies, overall and split semantic/syntactic.

    Candidates are the first restrict_vocab words (the trained vocabulary), so extra
    unseen words appended to a file never become answers.
    """
    _, sections = kv.evaluate_word_analogies(
        str(path), restrict_vocab=restrict_vocab, case_insensitive=True
    )
    total = next(s for s in sections if s["section"] == "Total accuracy")
    parts = [s for s in sections if s["section"] != "Total accuracy"]

    def accuracy(group: list[dict]) -> tuple[float | None, int]:
        right = sum(len(s["correct"]) for s in group)
        asked = right + sum(len(s["incorrect"]) for s in group)
        return (right / asked if asked else None), asked

    sem, sem_n = accuracy([s for s in parts if not s["section"].startswith("gram")])
    syn, syn_n = accuracy([s for s in parts if s["section"].startswith("gram")])
    acc, asked = accuracy([total])
    return {
        "accuracy": acc,
        "answered": asked,
        "semantic": sem,
        "semantic_answered": sem_n,
        "syntactic": syn,
        "syntactic_answered": syn_n,
    }


def evaluate(
    vectors: Path,
    eval_dir: Path = EVAL_DIR,
    trained_rows: int | None = None,
    heldout: set[str] | None = None,
    fallback: str | None = None,
    analogies: bool = True,
) -> dict:
    """All scores for one vector file.

    trained_rows: how many leading rows are trained vocabulary (default: all).
    heldout: words removed from training; adds held-out and seen pair subsets.
    """
    kv = KeyedVectors.load_word2vec_format(str(vectors), binary=False)
    lookup = make_lookup(kv, fallback)
    result: dict = {
        "vectors": str(vectors),
        "rows": len(kv),
        "dim": kv.vector_size,
        "fallback": fallback,
    }
    for name in PAIR_SETS:
        pairs = read_pairs(eval_dir / f"{name}.tsv")
        result[name] = pair_scores(lookup, kv, pairs)
        if heldout is not None and name in HELDOUT_SETS:
            with_heldout = [p for p in pairs if p[0] in heldout or p[1] in heldout]
            seen = [p for p in pairs if p[0] not in heldout and p[1] not in heldout]
            result[f"{name}_heldout"] = pair_scores(lookup, kv, with_heldout, interval=True)
            result[f"{name}_seen"] = pair_scores(lookup, kv, seen)
    if analogies:
        result["analogies"] = analogy_scores(
            kv, eval_dir / "analogies.txt", trained_rows or len(kv)
        )
    return result


def main() -> None:
    """Command-line entry point: print the scores of one vector file as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--heldout", type=Path, help="file of held-out words, one per line")
    parser.add_argument("--fallback", choices=["mean"], help="vector for unknown words")
    args = parser.parse_args()
    heldout = set(args.heldout.read_text().split()) if args.heldout else None
    print(json.dumps(evaluate(args.vectors, heldout=heldout, fallback=args.fallback), indent=2))


if __name__ == "__main__":
    main()
