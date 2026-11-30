"""Benchmark adapter for the Python BM25 libraries in the comparison.

Runs one library (rank_bm25, bm25s with the numpy or numba backend, bm25-rs) on one
dataset and writes a run file plus metadata, following docs/formats.md section 7.
bm25-rs runs from its own venv (python/.venv-bm25rs); the others from python/.venv.
Standard library only at import time, so each venv needs just its library.
"""

import argparse
import importlib
import json
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

UNKNOWN_WORD = "zzqqxxnotaword"
OVERHEAD_CALLS = 200

# system name -> (import name, distribution name for the version, notes)
LIBRARIES: dict[str, tuple[str, str, list[str]]] = {
    "rank-bm25": (
        "rank_bm25",
        "rank-bm25",
        ["Okapi + epsilon floor; top 100 by numpy argpartition"],
    ),
    "bm25s": (
        "bm25s",
        "bm25s",
        ["Lucene IDF (default method); float32; numpy backend"],
    ),
    "bm25s-numba": (
        "bm25s",
        "bm25s",
        ["Lucene IDF (default method); float32; numba backend"],
    ),
    "bm25-rs": (
        "bm25_rs",
        "bm25-rs",
        ["Okapi + epsilon floor; built from sdist; own venv"],
    ),
}


def load_tokens(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a token file ({"id", "tokens"} per line) into ids and token lists."""
    ids, tokens = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                ids.append(row["id"])
                tokens.append(row["tokens"])
    return ids, tokens


class Engine:
    """One library's index: build once, then answer top-k queries.

    `search` returns the library's native top-k object; `hits` converts it to
    (document position, score) pairs outside the timed region.
    """

    def __init__(self, system: str, module: Any) -> None:
        self.system = system
        self.module = module
        self.model: Any = None
        self.np: Any = None

    def build(self, docs: list[list[str]], joined: list[str], k1: float, b: float) -> None:
        """Build the index from token lists (or their space-joined form)."""
        if self.system == "rank-bm25":
            self.np = importlib.import_module("numpy")
            self.model = self.module.BM25Okapi(docs, k1=k1, b=b, epsilon=0.25)
        elif self.system in ("bm25s", "bm25s-numba"):
            backend = "numba" if self.system == "bm25s-numba" else "numpy"
            self.model = self.module.BM25(k1=k1, b=b, backend=backend)
            self.model.index(docs, show_progress=False)
        else:  # bm25-rs: its default tokenizer splits on whitespace, which recovers our tokens
            self.model = self.module.BM25Okapi(joined, k1=k1, b=b, epsilon=0.25)

    def search(self, query: list[str], k: int) -> Any:
        """Native top k for one tokenized query."""
        if self.system == "rank-bm25":
            np = self.np
            scores = self.model.get_scores(query)
            if k < len(scores):
                top = np.argpartition(-scores, k)[:k]
            else:
                top = np.arange(len(scores))
            return top[np.argsort(-scores[top], kind="stable")], scores
        if self.system in ("bm25s", "bm25s-numba"):
            backend = "numba" if self.system == "bm25s-numba" else "numpy"
            k = min(k, self.model.scores["num_docs"])
            return self.model.retrieve(
                [query],
                k=k,
                show_progress=False,
                n_threads=1,
                backend_selection=backend,
            )
        return self.model.get_top_n_indices(query, k)

    def hits(self, result: Any) -> list[tuple[int, float]]:
        """Convert a native result to (document position, score) pairs."""
        if self.system == "rank-bm25":
            top, scores = result
            return [(int(i), float(scores[i])) for i in top]
        if self.system in ("bm25s", "bm25s-numba"):
            docs, scores = result
            return [(int(d), float(s)) for d, s in zip(docs[0], scores[0], strict=True)]
        return [(int(i), float(s)) for i, s in result]


def run(args: argparse.Namespace) -> None:
    """Load, build, warm up, time, probe overhead and write outputs."""
    import_name, dist_name, notes = LIBRARIES[args.library]
    module = importlib.import_module(import_name)
    doc_ids, docs = load_tokens(args.corpus)
    query_ids, queries = load_tokens(args.queries)
    joined = [" ".join(tokens) for tokens in docs]
    if args.load_only:
        return

    engine = Engine(args.library, module)
    k1 = 1.5 if args.k1 is None else args.k1
    b = 0.75 if args.b is None else args.b
    build_ms = []
    for _ in range(1 if args.memory_run else max(args.build_repeats, 1)):
        engine.model = None  # free the previous index before building the next
        started = time.perf_counter()
        try:
            engine.build(docs, joined, k1, b)
        except Exception as err:  # library refused the input
            print(f"library error: {err!r}", file=sys.stderr)
            sys.exit(3)
        build_ms.append((time.perf_counter() - started) * 1e3)

    if args.memory_run:
        for query in queries:
            engine.search(query, args.k)
        return

    for query in queries:  # warm-up (also triggers numba JIT compilation)
        engine.search(query, args.k)
    latencies: list[list[float]] = [[] for _ in queries]
    last: list[Any] = [None] * len(queries)
    pass_total_ms = []
    for _ in range(max(args.timed_passes, 1)):
        pass_started = time.perf_counter()
        for q, query in enumerate(queries):
            started = time.perf_counter()
            result = engine.search(query, args.k)
            latencies[q].append((time.perf_counter() - started) * 1e6)
            last[q] = result
        pass_total_ms.append((time.perf_counter() - pass_started) * 1e3)

    probe = []
    for _ in range(OVERHEAD_CALLS):
        started = time.perf_counter()
        engine.search([UNKNOWN_WORD], args.k)
        probe.append((time.perf_counter() - started) * 1e6)

    with args.out.open("w", encoding="utf-8") as f:
        for q, result in enumerate(last):
            hits = [
                {"doc_id": doc_ids[doc], "rank": rank, "score": score}
                for rank, (doc, score) in enumerate(engine.hits(result), start=1)
            ]
            line = {
                "query_id": query_ids[q],
                "latency_us": statistics.median(latencies[q]),
                "latency_runs_us": latencies[q],
                "hits": hits,
            }
            f.write(json.dumps(line) + "\n")

    params: dict[str, Any] = {"k1": k1, "b": b, "k": args.k}
    if args.library in ("rank-bm25", "bm25-rs"):
        params["epsilon"] = 0.25
    else:
        params["method"] = "lucene"
    runtime = f"python {sys.version.split()[0]}"
    if args.library == "bm25s-numba":
        runtime += f" + numba {metadata.version('numba')}"
    meta = {
        "system": args.library,
        "library": dist_name,
        "library_version": metadata.version(dist_name),
        "runtime": runtime,
        "mode": args.mode,
        "params": params,
        "tokenizer": "simple-v1",
        "num_docs": len(docs),
        "num_queries": len(queries),
        "index_build_ms": statistics.median(build_ms),
        "index_build_runs_ms": build_ms,
        "timed_passes": len(pass_total_ms),
        "pass_total_ms": pass_total_ms,
        "overhead_us": statistics.median(probe),
        "notes": notes,
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    """Command-line entry point (flags as in docs/formats.md section 7)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True, choices=sorted(LIBRARIES))
    parser.add_argument("--mode", required=True, choices=["matched", "defaults"])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--k1", type=float)
    parser.add_argument("--b", type=float)
    parser.add_argument("--timed-passes", type=int, default=5)
    parser.add_argument("--build-repeats", type=int, default=3)
    parser.add_argument("--memory-run", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "defaults":
        print(
            "error: defaults mode is not implemented yet (stage 1 is matched only)",
            file=sys.stderr,
        )
        sys.exit(2)
    run(args)


if __name__ == "__main__":
    main()
