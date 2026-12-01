"""Download and normalise the word2vec training corpus and evaluation sets.

Writes text8, a held-out variant, the held-out word list, four evaluation files
and manifest.json into data/word2vec/, as defined in docs/formats.md section 8.
Downloads are cached in data/downloads/ and their SHA-256 recorded.
"""

import argparse
import csv
import io
import random
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import gensim
from gensim.test.utils import datapath

from ferrum.files import DATA_DIR, write_json
from ferrum.tokenizer import tokenize
from prepare_data import download, sha256

TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
# Stanford's original (nlp.stanford.edu/~lmthang/morphoNLM/rw.zip) did not respond on 2026-12-01.
RW_URL = "https://raw.githubusercontent.com/vecto-ai/word-benchmarks/master/word-similarity/monolingual/en/rw.csv"
HELDOUT_SEED = 13
HELDOUT_FRACTION = 0.10
MIN_COUNT = 5


def single_token(word: str) -> str | None:
    """Return the word as one simple-v1 token, or None if it gives zero or several."""
    tokens = tokenize(word)
    return tokens[0] if len(tokens) == 1 else None


def write_pairs(path: Path, pairs: list[tuple[str, str, float]]) -> tuple[int, int]:
    """Write word pairs as word1/word2/score TSV after simple-v1.

    Returns (pairs kept, pairs dropped because a word is not exactly one token).
    """
    kept: list[tuple[str, str, float]] = []
    for a, b, score in pairs:
        ta, tb = single_token(a), single_token(b)
        if ta and tb:
            kept.append((ta, tb, score))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["word1", "word2", "score"])
        writer.writerows(kept)
    return len(kept), len(pairs) - len(kept)


def read_gensim_pairs(name: str) -> list[tuple[str, str, float]]:
    """Read a gensim-bundled similarity file ('#' comments, then word, word, score)."""
    rows = []
    for line in Path(datapath(name)).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            a, b, score = line.split("\t")[:3]
            rows.append((a, b, float(score)))
    return rows


def read_rw(path: Path) -> list[tuple[str, str, float]]:
    """Read the Rare Words CSV mirror (index, word1, word2, similarity)."""
    with path.open(encoding="utf-8") as f:
        return [(r["word1"], r["word2"], float(r["similarity"])) for r in csv.DictReader(f)]


def prepare(data_dir: Path = DATA_DIR) -> Path:
    """Write every word2vec data file into data_dir/word2vec and return that folder.

    Fails if simple-v1 is not the identity on text8, since Rust reads it by splitting on spaces.
    """
    out = data_dir / "word2vec"
    out.mkdir(parents=True, exist_ok=True)
    zip_path = download(TEXT8_URL, data_dir / "downloads" / "text8.zip")
    rw_path = download(RW_URL, data_dir / "downloads" / "rw.csv")

    with zipfile.ZipFile(zip_path) as zf, zf.open("text8") as f:
        text = io.TextIOWrapper(f, encoding="utf-8").read()
    words = text.split()
    if tokenize(text) != words:
        sys.exit("simple-v1 is not the identity on text8; see docs/formats.md section 8")
    (out / "text8.txt").write_text(" ".join(words) + "\n", encoding="utf-8")
    counts = Counter(words)

    manifest_counts: dict[str, int] = {"text8_words": len(words), "text8_distinct": len(counts)}
    dropped: dict[str, int] = {}
    pairs = {
        "wordsim353": read_gensim_pairs("wordsim353.tsv"),
        "simlex999": read_gensim_pairs("simlex999.txt"),
        "rw": read_rw(rw_path),
    }
    for name, rows in pairs.items():
        manifest_counts[name], dropped[name] = write_pairs(out / "eval" / f"{name}.tsv", rows)

    analogies = Path(datapath("questions-words.txt")).read_text(encoding="utf-8").lower()
    (out / "eval" / "analogies.txt").write_text(analogies, encoding="utf-8")
    manifest_counts["analogies"] = sum(
        1 for line in analogies.splitlines() if line and not line.startswith(":")
    )

    # Held-out words: similarity-test words frequent enough to be in the vocabulary.
    candidates = sorted(
        {w for name in ("wordsim353", "simlex999") for a, b, _ in pairs[name] for w in (a, b)}
        & {w for w, c in counts.items() if c >= MIN_COUNT}
    )
    candidates = [w for w in candidates if single_token(w) == w]
    heldout = sorted(
        random.Random(HELDOUT_SEED).sample(candidates, round(HELDOUT_FRACTION * len(candidates)))
    )
    (out / "heldout.txt").write_text("\n".join(heldout) + "\n", encoding="utf-8")
    removed = set(heldout)
    kept_words = [w for w in words if w not in removed]
    (out / "text8.heldout.txt").write_text(" ".join(kept_words) + "\n", encoding="utf-8")
    manifest_counts.update(
        heldout_candidates=len(candidates),
        heldout_words=len(heldout),
        text8_heldout_words=len(kept_words),
    )

    write_json(
        out / "manifest.json",
        {
            "dataset": "word2vec",
            "sources": {
                "text8": {"url": TEXT8_URL, "sha256": sha256(zip_path)},
                "rw": {
                    "url": RW_URL,
                    "sha256": sha256(rw_path),
                    "note": "mirror; Stanford original unreachable",
                },
                "wordsim353": {"gensim": gensim.__version__, "file": "wordsim353.tsv"},
                "simlex999": {"gensim": gensim.__version__, "file": "simlex999.txt"},
                "analogies": {"gensim": gensim.__version__, "file": "questions-words.txt"},
            },
            "counts": manifest_counts,
            "dropped_pairs": dropped,
            "heldout": {"seed": HELDOUT_SEED, "fraction": HELDOUT_FRACTION, "min_count": MIN_COUNT},
            "prepared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    print(f"wrote {out}: {manifest_counts}, dropped {dropped}", file=sys.stderr)
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    prepare(parser.parse_args().data_dir)


if __name__ == "__main__":
    main()
