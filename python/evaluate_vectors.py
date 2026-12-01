"""Score a word-vector file on word similarity and analogies, the same way for every system.

Similarity: Spearman rho between human scores and cosine similarity, on the pairs
whose two words both have vectors (coverage reported). Analogies: gensim's
evaluate_word_analogies on the Google set. Used by run_word2vec.py.
"""

import argparse
import csv
import json
from pathlib import Path

from gensim.models import KeyedVectors
from scipy.stats import spearmanr

from ferrum.files import DATA_DIR

EVAL_DIR = DATA_DIR / "word2vec" / "eval"
PAIR_SETS = ("wordsim353", "simlex999", "rw")


def read_pairs(path: Path) -> list[tuple[str, str, float]]:
    """Read a word1/word2/score TSV written by prepare_word2vec.py."""
    with path.open(encoding="utf-8") as f:
        return [
            (r["word1"], r["word2"], float(r["score"])) for r in csv.DictReader(f, delimiter="\t")
        ]


def pair_scores(kv: KeyedVectors, pairs: list[tuple[str, str, float]]) -> dict:
    """Spearman rho on covered pairs, with coverage counts.

    A pair is covered when both words have vectors; uncovered pairs are left out.
    """
    covered = [(a, b, s) for a, b, s in pairs if a in kv.key_to_index and b in kv.key_to_index]
    human = [s for _, _, s in covered]
    model = [float(kv.similarity(a, b)) for a, b, _ in covered]
    rho = spearmanr(human, model).statistic if len(covered) > 1 else None
    return {
        "spearman": None if rho is None else float(rho),
        "pairs": len(pairs),
        "covered": len(covered),
    }


def analogy_scores(kv: KeyedVectors, path: Path) -> dict:
    """Accuracy on the Google analogies, overall and split semantic/syntactic.

    gensim skips questions with a word outside the 300,000 most frequent words.
    """
    _, sections = kv.evaluate_word_analogies(
        str(path), restrict_vocab=300_000, case_insensitive=True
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


def evaluate(vectors: Path, eval_dir: Path = EVAL_DIR) -> dict:
    """All scores for one vector file, as a flat-ish dict."""
    kv = KeyedVectors.load_word2vec_format(str(vectors), binary=False)
    result: dict = {"vectors": str(vectors), "vocab_size": len(kv), "dim": kv.vector_size}
    for name in PAIR_SETS:
        result[name] = pair_scores(kv, read_pairs(eval_dir / f"{name}.tsv"))
    result["analogies"] = analogy_scores(kv, eval_dir / "analogies.txt")
    return result


def main() -> None:
    """Command-line entry point: print the scores of one vector file as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("vectors", type=Path)
    print(json.dumps(evaluate(parser.parse_args().vectors), indent=2))


if __name__ == "__main__":
    main()
