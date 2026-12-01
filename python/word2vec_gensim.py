"""Train the gensim Word2Vec reference with the same settings as our Rust trainer.

Skip-gram, negative sampling, one worker thread, text8 in 10,000-word sentences
(gensim's Text8Corpus). Saves word2vec text format plus <out>.meta.json with
timings, so run_word2vec.py can score and time both systems the same way.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import gensim
from gensim.models import Word2Vec
from gensim.models.word2vec import Text8Corpus


def train(corpus: Path, out: Path, seed: int, epochs: int, dim: int) -> dict:
    """Train, save vectors and metadata, and return the metadata.

    Exits if PYTHONHASHSEED is unset: gensim seeds vectors via Python's hash().
    """
    if os.environ.get("PYTHONHASHSEED") is None:
        sys.exit("set PYTHONHASHSEED (gensim's vector init uses Python's hash())")
    sentences = Text8Corpus(str(corpus))
    model = Word2Vec(
        sg=1,
        hs=0,
        negative=5,
        ns_exponent=0.75,
        vector_size=dim,
        window=5,
        min_count=5,
        sample=1e-3,
        alpha=0.025,
        min_alpha=0.0001,
        epochs=epochs,
        workers=1,
        seed=seed,
    )
    t0 = time.perf_counter()
    model.build_vocab(sentences)
    vocab_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    model.train(sentences, total_examples=model.corpus_count, epochs=model.epochs)
    train_seconds = time.perf_counter() - t1

    out.parent.mkdir(parents=True, exist_ok=True)
    model.wv.save_word2vec_format(str(out), binary=False)
    meta = {
        "system": "gensim",
        "version": gensim.__version__,
        "corpus": str(corpus),
        "params": {
            "dim": dim,
            "window": 5,
            "negative": 5,
            "ns_exponent": 0.75,
            "sample": 1e-3,
            "alpha": 0.025,
            "min_alpha": 0.0001,
            "epochs": epochs,
            "seed": seed,
        },
        "min_count": 5,
        "threads": 1,  # one training worker; gensim adds a job-producer thread
        "vocab_size": len(model.wv),
        "raw_words": model.corpus_total_words,
        "vocab_seconds": vocab_seconds,
        "train_seconds": train_seconds,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
    }
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dim", type=int, default=100)
    args = parser.parse_args()
    meta = train(args.corpus, args.out, args.seed, args.epochs, args.dim)
    print(f"gensim seed {args.seed}: train {meta['train_seconds']:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
