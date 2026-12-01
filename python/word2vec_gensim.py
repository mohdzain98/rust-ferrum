"""Train the gensim Word2Vec or FastText reference with the same settings as our Rust trainer.

Skip-gram, negative sampling, one worker thread, text8 in 10,000-word sentences
(gensim's Text8Corpus). Saves word2vec text format plus <out>.meta.json with
timings; FastText also saves n-gram vectors for --extra-words it never saw.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import gensim
from gensim.models import FastText, KeyedVectors, Word2Vec
from gensim.models.word2vec import Text8Corpus

# FastText n-gram settings, matching our --subwords defaults.
MIN_N, MAX_N, BUCKETS = 3, 6, 2_000_000


def read_words(path: Path | None) -> list[str]:
    """Non-empty lines of a word-list file, or [] when no file is given."""
    if path is None:
        return []
    return [w.strip() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()]


def save_with_extra(wv: KeyedVectors, extra: list[str], out: Path) -> int:
    """Save vocabulary vectors, then n-gram vectors for unseen extra words.

    Returns how many extra words were added (vocabulary words and repeats skipped).
    """
    new = list(dict.fromkeys(w for w in extra if w not in wv.key_to_index))
    if not new:
        wv.save_word2vec_format(str(out), binary=False)
        return 0
    kv = KeyedVectors(vector_size=wv.vector_size)
    kv.add_vectors(list(wv.index_to_key), wv.vectors)
    kv.add_vectors(new, [wv.get_vector(w) for w in new])
    kv.save_word2vec_format(str(out), binary=False)
    return len(new)


def train(args: argparse.Namespace) -> dict:
    """Train, save vectors and metadata, and return the metadata.

    Exits if PYTHONHASHSEED is unset: gensim seeds vectors via Python's hash().
    """
    if os.environ.get("PYTHONHASHSEED") is None:
        sys.exit("set PYTHONHASHSEED (gensim's vector init uses Python's hash())")
    sentences = Text8Corpus(str(args.corpus))
    common = dict(
        sg=1,
        hs=0,
        negative=5,
        ns_exponent=0.75,
        vector_size=args.dim,
        window=5,
        min_count=5,
        sample=1e-3,
        alpha=0.025,
        min_alpha=0.0001,
        epochs=args.epochs,
        workers=1,
        seed=args.seed,
    )
    if args.fasttext:
        model = FastText(min_n=MIN_N, max_n=MAX_N, bucket=BUCKETS, **common)
    else:
        model = Word2Vec(**common)
    t0 = time.perf_counter()
    model.build_vocab(sentences)
    vocab_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    model.train(sentences, total_examples=model.corpus_count, epochs=model.epochs)
    train_seconds = time.perf_counter() - t1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra = read_words(args.extra_words) if args.fasttext else []
    extra_count = save_with_extra(model.wv, extra, args.out)
    params = {k: common[k] for k in ("window", "negative", "ns_exponent", "sample", "alpha")}
    params.update(dim=args.dim, min_alpha=0.0001, epochs=args.epochs, seed=args.seed)
    meta = {
        "system": "gensim-fasttext" if args.fasttext else "gensim",
        "version": gensim.__version__,
        "corpus": str(args.corpus),
        "params": params,
        "subwords": (
            {"min_n": MIN_N, "max_n": MAX_N, "buckets": BUCKETS} if args.fasttext else None
        ),
        "extra_words": extra_count,
        "min_count": 5,
        "threads": 1,  # one training worker; gensim adds a job-producer thread
        "vocab_size": len(model.wv),
        "raw_words": model.corpus_total_words,
        "vocab_seconds": vocab_seconds,
        "train_seconds": train_seconds,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
    }
    Path(f"{args.out}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--fasttext", action="store_true", help="train FastText (n-grams)")
    parser.add_argument("--extra-words", type=Path, help="unseen words to save (FastText only)")
    args = parser.parse_args()
    meta = train(args)
    print(
        f"{meta['system']} seed {args.seed}: train {meta['train_seconds']:.1f} s", file=sys.stderr
    )


if __name__ == "__main__":
    main()
