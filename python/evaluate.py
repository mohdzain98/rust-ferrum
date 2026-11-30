"""Scores and compares run files with one shared implementation.

Subcommands: `score` (recall@10, nDCG@10, latency -> results.csv, per_query.csv),
`compare` (same scores and rankings?), `significance` (paired randomization test
against a baseline) and `parity` (same tokens in Rust and Python?). See docs/formats.md.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ferrum.files import Qrels, meta_path, read_jsonl, read_qrels, write_csv
from ferrum.metrics import ndcg_at_k, recall_at_k
from ferrum.tokenizer import indexed_text, tokenize

K = 10


def load_run(path: Path) -> dict[str, dict[str, Any]]:
    """Load a run file keyed by query_id."""
    return {line["query_id"]: line for line in read_jsonl(path)}


def per_query_metrics(run: dict[str, dict[str, Any]], qrels: Qrels) -> dict[str, dict[str, float]]:
    """recall@10 and nDCG@10 for every judged query; missing queries score 0."""
    out = {}
    for query_id, relevant in qrels.items():
        hits = run.get(query_id, {}).get("hits", [])
        ranked = [hit["doc_id"] for hit in sorted(hits, key=lambda h: h["rank"])]
        out[query_id] = {
            "recall@10": recall_at_k(ranked, relevant, K),
            "ndcg@10": ndcg_at_k(ranked, relevant, K),
        }
    return out


def pytrec_check(
    run: dict[str, dict[str, Any]], qrels: Qrels, ours: dict[str, dict[str, float]]
) -> float:
    """Recompute the metrics with pytrec_eval and return the largest difference.

    Scores are replaced by -rank so pytrec_eval sees exactly our order (it breaks ties differently).
    """
    import pytrec_eval

    trec_run = {
        query_id: {hit["doc_id"]: -float(hit["rank"]) for hit in line["hits"]}
        for query_id, line in run.items()
        if query_id in qrels
    }
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10"})
    theirs = evaluator.evaluate(trec_run)
    worst = 0.0
    for query_id, metrics in ours.items():
        reference = theirs.get(query_id, {"ndcg_cut_10": 0.0, "recall_10": 0.0})
        worst = max(
            worst,
            abs(metrics["ndcg@10"] - reference["ndcg_cut_10"]),
            abs(metrics["recall@10"] - reference["recall_10"]),
        )
    return worst


def score_runs(
    run_paths: list[Path],
    qrels_path: Path,
    out_dir: Path,
    split: str,
    run_id: str,
    check_pytrec: bool = True,
) -> list[dict[str, Any]]:
    """Score each run and write results.csv and per_query.csv into out_dir.

    Raises if our metrics disagree with pytrec_eval by more than 1e-9.
    """
    qrels = read_qrels(qrels_path)
    summary, per_query_rows = [], []
    for path in run_paths:
        run = load_run(path)
        meta = json.loads(meta_path(path).read_text(encoding="utf-8"))
        metrics = per_query_metrics(run, qrels)
        if check_pytrec:
            worst = pytrec_check(run, qrels, metrics)
            if worst > 1e-9:
                raise RuntimeError(f"{path.name}: metrics differ from pytrec_eval by {worst}")
        latencies = np.array([line["latency_us"] for line in run.values()])
        summary.append(
            {
                "system": meta["system"],
                "split": split,
                "num_queries": len(metrics),
                "recall@10": round(float(np.mean([m["recall@10"] for m in metrics.values()])), 4),
                "ndcg@10": round(float(np.mean([m["ndcg@10"] for m in metrics.values()])), 4),
                "latency_p50_us": round(float(np.percentile(latencies, 50)), 1),
                "latency_p95_us": round(float(np.percentile(latencies, 95)), 1),
                "index_build_ms": round(meta["index_build_ms"], 1),
                "run_id": run_id,
            }
        )
        per_query_rows += [
            {
                "system": meta["system"],
                "query_id": query_id,
                **{m: round(v, 6) for m, v in values.items()},
            }
            for query_id, values in metrics.items()
        ]
    write_csv(out_dir / "results.csv", summary)
    write_csv(out_dir / "per_query.csv", per_query_rows)
    return summary


def compare_runs(path_a: Path, path_b: Path, k: int = K) -> dict[str, Any]:
    """Compare two runs: score differences on shared hits and top-k agreement.

    Rankings can differ only where scores tie to within floating-point noise.
    """
    run_a, run_b = load_run(path_a), load_run(path_b)
    max_abs, max_rel, same_topk, overlap = 0.0, 0.0, 0, []
    for query_id, line_a in run_a.items():
        hits_a = {h["doc_id"]: h["score"] for h in line_a["hits"]}
        hits_b = {h["doc_id"]: h["score"] for h in run_b.get(query_id, {"hits": []})["hits"]}
        for doc_id in hits_a.keys() & hits_b.keys():
            diff = abs(hits_a[doc_id] - hits_b[doc_id])
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, diff / max(abs(hits_b[doc_id]), 1e-300))
        top_a = [h["doc_id"] for h in line_a["hits"][:k]]
        top_b = [h["doc_id"] for h in run_b.get(query_id, {"hits": []})["hits"][:k]]
        same_topk += top_a == top_b
        overlap.append(len(set(top_a) & set(top_b)) / max(len(top_a), len(top_b), 1))
    return {
        "a": path_a.name,
        "b": path_b.name,
        "num_queries": len(run_a),
        "max_abs_score_diff": max_abs,
        "max_rel_score_diff": max_rel,
        f"identical_top{k}_fraction": same_topk / max(len(run_a), 1),
        f"mean_top{k}_overlap": float(np.mean(overlap)) if overlap else 0.0,
    }


def paired_randomization_test(
    baseline: np.ndarray, system: np.ndarray, permutations: int = 10_000, seed: int = 0
) -> float:
    """Two-sided p-value that the mean per-query difference is zero.

    Randomly flips the sign of each query's difference; seeded so reruns agree.
    """
    diffs = system - baseline
    observed = abs(diffs.mean())
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(permutations, len(diffs)))
    extreme = np.count_nonzero(np.abs((signs * diffs).mean(axis=1)) >= observed - 1e-12)
    return (extreme + 1) / (permutations + 1)


def significance(
    per_query_path: Path, baseline: str, out_path: Path | None = None
) -> list[dict[str, Any]]:
    """Compare every system in per_query.csv against `baseline`, per metric.

    Writes significance.csv when out_path is given.
    """
    with per_query_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_system: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        by_system.setdefault(row["system"], {})[row["query_id"]] = row
    base = by_system[baseline]
    query_ids = sorted(base)
    results = []
    for system, values in by_system.items():
        if system == baseline:
            continue
        for metric in ("ndcg@10", "recall@10"):
            a = np.array([float(base[q][metric]) for q in query_ids])
            b = np.array([float(values[q][metric]) for q in query_ids])
            results.append(
                {
                    "system": system,
                    "baseline": baseline,
                    "metric": metric,
                    "mean_diff": round(float((b - a).mean()), 6),
                    "wins": int((b > a).sum()),
                    "losses": int((b < a).sum()),
                    "ties": int((b == a).sum()),
                    "p_value": round(paired_randomization_test(a, b), 4),
                }
            )
    if out_path and results:
        write_csv(out_path, results)
    return results


# ---- Library comparison (docs/projects/01b-bm25-comparison.md, section 5) ----


def apply_ranking_rules(
    query_id: str, hits: list[dict[str, Any]]
) -> tuple[dict[str, float], int, int]:
    """Apply the comparison ranking rules to one query's hits.

    Drops hits whose doc ID equals the query ID, then hits with score <= 0; returns
    {doc_id: score} and the two drop counts. Ordering is left to `ranked_ids`.
    """
    kept = {h["doc_id"]: float(h["score"]) for h in hits if h["doc_id"] != query_id}
    dropped_identical = len(hits) - len(kept)
    positive = {doc: score for doc, score in kept.items() if score > 0}
    return positive, dropped_identical, len(kept) - len(positive)


def ranked_ids(scores: dict[str, float]) -> list[str]:
    """Order doc IDs as trec_eval does: score descending, ties by doc ID descending."""
    by_id_desc = sorted(scores, reverse=True)
    return sorted(by_id_desc, key=lambda doc: -scores[doc])  # stable: keeps ID order on ties


def score_comparison_run(
    run: dict[str, dict[str, Any]], qrels: Qrels
) -> tuple[dict[str, dict[str, float]], int, int]:
    """Per-query recall@10 and nDCG@10 under the ranking rules, plus drop totals.

    Stops with an error if pytrec_eval disagrees by more than 1e-9 on any query.
    """
    import pytrec_eval

    per_query: dict[str, dict[str, float]] = {}
    trec_run: dict[str, dict[str, float]] = {}
    dropped_identical = dropped_nonpositive = 0
    for query_id, relevant in qrels.items():
        scores, identical, nonpositive = apply_ranking_rules(
            query_id, run.get(query_id, {}).get("hits", [])
        )
        dropped_identical += identical
        dropped_nonpositive += nonpositive
        ranked = ranked_ids(scores)
        per_query[query_id] = {
            "ndcg@10": ndcg_at_k(ranked, relevant, K),
            "recall@10": recall_at_k(ranked, relevant, K),
        }
        if scores:
            trec_run[query_id] = scores
    theirs = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10"}).evaluate(trec_run)
    for query_id, ours in per_query.items():
        ref = theirs.get(query_id, {"ndcg_cut_10": 0.0, "recall_10": 0.0})
        worst = max(
            abs(ours["ndcg@10"] - ref["ndcg_cut_10"]), abs(ours["recall@10"] - ref["recall_10"])
        )
        if worst > 1e-9:
            raise RuntimeError(f"query {query_id}: metrics differ from pytrec_eval by {worst}")
    return per_query, dropped_identical, dropped_nonpositive


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def comparison_significance(
    per_query: dict[str, dict[str, dict[str, float]]], baseline: str
) -> list[dict[str, Any]]:
    """Paired randomization test of every system against `baseline`, Holm-corrected per metric.

    `per_query` maps system -> query -> metrics; all systems share the same queries.
    """
    rows: list[dict[str, Any]] = []
    query_ids = sorted(per_query[baseline])
    for metric in ("ndcg@10", "recall@10"):
        base = np.array([per_query[baseline][q][metric] for q in query_ids])
        metric_rows = []
        for system, values in per_query.items():
            if system == baseline:
                continue
            other = np.array([values[q][metric] for q in query_ids])
            metric_rows.append(
                {
                    "system": system,
                    "baseline": baseline,
                    "metric": metric,
                    "mean_diff": round(float((other - base).mean()), 6),
                    "wins": int((other > base).sum()),
                    "losses": int((other < base).sum()),
                    "ties": int((other == base).sum()),
                    "p_value": paired_randomization_test(base, other),
                }
            )
        for row, adjusted in zip(
            metric_rows, holm([r["p_value"] for r in metric_rows]), strict=True
        ):
            row["p_value"] = round(row["p_value"], 4)
            row["p_holm"] = round(adjusted, 4)
        rows += metric_rows
    return rows


def score_agreement(
    run: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    k: int = K,
    scale: float = 1.0,
) -> dict[str, float]:
    """Score and top-k agreement with a reference run, after the ranking rules.

    `scale` divides this run's scores first (Tantivy = Lucene x (1 + k1)).
    """
    max_abs = 0.0
    same_top = 0
    for query_id, ref_line in reference.items():
        ref_scores, _, _ = apply_ranking_rules(query_id, ref_line["hits"])
        scores, _, _ = apply_ranking_rules(query_id, run.get(query_id, {}).get("hits", []))
        for doc in ref_scores.keys() & scores.keys():
            max_abs = max(max_abs, abs(ref_scores[doc] - scores[doc] / scale))
        same_top += ranked_ids(ref_scores)[:k] == ranked_ids(scores)[:k]
    return {
        "max_abs_score_diff": max_abs,
        f"identical_top{k}_fraction": round(same_top / max(len(reference), 1), 4),
    }


def tokenizer_parity(rust_tokens_path: Path, input_path: Path) -> list[dict[str, Any]]:
    """Return every row where Rust and Python tokens differ (empty list = parity)."""
    rust = {row["id"]: row["tokens"] for row in read_jsonl(rust_tokens_path)}
    mismatches = []
    for row in read_jsonl(input_path):
        python_tokens = tokenize(indexed_text(row))
        if rust.get(row["id"]) != python_tokens:
            mismatches.append(
                {"id": row["id"], "rust": rust.get(row["id"]), "python": python_tokens}
            )
    return mismatches


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="metrics for one or more runs")
    score.add_argument("--qrels", type=Path, required=True)
    score.add_argument("--runs", type=Path, nargs="+", required=True)
    score.add_argument("--out-dir", type=Path, required=True)
    score.add_argument("--split", default="test")
    score.add_argument("--run-id", default="manual")

    compare = sub.add_parser("compare", help="score and ranking agreement of two runs")
    compare.add_argument("--a", type=Path, required=True)
    compare.add_argument("--b", type=Path, required=True)

    sig = sub.add_parser("significance", help="paired randomization test vs a baseline")
    sig.add_argument("--per-query", type=Path, required=True)
    sig.add_argument("--baseline", default="rust-bm25")

    parity = sub.add_parser("parity", help="Rust vs Python tokenizer check")
    parity.add_argument("--rust-tokens", type=Path, required=True)
    parity.add_argument("--input", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "score":
        for row in score_runs(args.runs, args.qrels, args.out_dir, args.split, args.run_id):
            print(row)
    elif args.command == "significance":
        for row in significance(args.per_query, args.baseline):
            print(row)
    elif args.command == "compare":
        print(json.dumps(compare_runs(args.a, args.b), indent=2))
    else:
        mismatches = tokenizer_parity(args.rust_tokens, args.input)
        for m in mismatches[:5]:
            print(m, file=sys.stderr)
        print(f"{len(mismatches)} mismatching rows")
        sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
