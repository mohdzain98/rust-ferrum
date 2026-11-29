"""Reference BM25 baseline using Python rank_bm25 (BM25Okapi).

Indexes the corpus with the shared simple-v1 tokenizer, runs every query and
writes a run file plus .meta.json in the same format as the Rust CLI
(docs/formats.md section 3), timing each query the same way.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from ferrum.files import meta_path, read_jsonl, write_json, write_jsonl
from ferrum.tokenizer import TOKENIZER_NAME, indexed_text, tokenize


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k best positive scores, best first.

    Ties go to the lower document index, matching the Rust top_k.
    """
    candidates = np.flatnonzero(scores > 0)
    order = np.lexsort((candidates, -scores[candidates]))  # last key sorts first
    return candidates[order[:k]]


def run_baseline(
    corpus_path: Path,
    queries_path: Path,
    out_path: Path,
    k: int = 100,
    k1: float = 1.5,
    b: float = 0.75,
    epsilon: float = 0.25,
    system: str = "py-rank-bm25",
) -> Path:
    """Run rank_bm25 over every query and write the run and meta files.

    Latency covers tokenize + get_scores + top-k, like the Rust side.
    """
    docs = read_jsonl(corpus_path)
    queries = read_jsonl(queries_path)
    print(f"loaded {len(docs)} documents, {len(queries)} queries", file=sys.stderr)

    started = time.perf_counter()
    model = BM25Okapi([tokenize(indexed_text(d)) for d in docs], k1=k1, b=b, epsilon=epsilon)
    index_build_ms = (time.perf_counter() - started) * 1e3

    lines = []
    for query in queries:
        started = time.perf_counter()
        scores = model.get_scores(tokenize(query["text"]))
        best = top_k(scores, k)
        latency_us = (time.perf_counter() - started) * 1e6
        hits = [
            {"doc_id": docs[i]["id"], "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(best, start=1)
        ]
        lines.append({"query_id": query["id"], "latency_us": latency_us, "hits": hits})

    write_jsonl(out_path, lines)
    write_json(
        meta_path(out_path),
        {
            "system": system,
            "tokenizer": TOKENIZER_NAME,
            "params": {"k1": k1, "b": b, "epsilon": epsilon, "k": k},
            "corpus": str(corpus_path),
            "queries": str(queries_path),
            "num_docs": len(docs),
            "num_queries": len(queries),
            "index_build_ms": index_build_ms,
        },
    )
    print(f"wrote {out_path}", file=sys.stderr)
    return out_path


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--epsilon", type=float, default=0.25)
    args = parser.parse_args()
    run_baseline(args.corpus, args.queries, args.out, args.k, args.k1, args.b, args.epsilon)


if __name__ == "__main__":
    main()
