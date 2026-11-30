"""Run the BM25 library comparison for one dataset and mode, then score it.

Builds every adapter, runs each system (timing run, then 5 memory runs and 5
load-only runs under /usr/bin/time -l), all single-threaded and one at a time, and
writes results to experiments/bm25-compare/<dataset>/<mode>/. Raw runs and progress go to
.cache/compare/ (git-ignored) after every step, so `--resume RUN_ID` can finish a stopped run
or add systems to it; each system records the git commit it ran on.
"""

import argparse
import csv
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from evaluate import (
    apply_ranking_rules,
    comparison_significance,
    load_run,
    ranked_ids,
    score_agreement,
    score_comparison_run,
)
from ferrum import env
from ferrum.files import (
    DATA_DIR,
    EXPERIMENTS_DIR,
    REPO_ROOT,
    read_qrels,
    write_csv,
    write_json,
)

SCORED_STATUSES = ("ok", "approximate", "unverified")
SINGLE_THREAD_ENV = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "GOMAXPROCS": "1",
    "NODE_ENV": "production",
}
FULL_BUDGET_S = 30 * 60  # beyond this, retry with one timed pass (plan section 4)
REDUCED_BUDGET_S = 2 * 60 * 60  # beyond this, the system is recorded as a timeout
MEMORY_REPEATS = 5
CACHE_DIR = REPO_ROOT / ".cache" / "compare"

PY = REPO_ROOT / "python" / ".venv" / "bin" / "python"
PY_BM25RS = REPO_ROOT / "python" / ".venv-bm25rs" / "bin" / "python"
RUST_BIN = REPO_ROOT / "compare" / "rust" / "target" / "release" / "compare-rust"
GO_BIN = REPO_ROOT / "compare" / "go" / "bin" / "compare-go"
NODE_ADAPTER = REPO_ROOT / "compare" / "node" / "adapter.mjs"
PY_ADAPTER = REPO_ROOT / "compare" / "python" / "adapter.py"


@dataclass(frozen=True)
class System:
    """One library configuration in the comparison.

    `match` is "exact-variant" (same Okapi-epsilon formula as ours), "variant"
    (same inputs, different BM25 variant) or "approximate" (more than the variant differs).
    """

    name: str
    command: tuple[str, ...]
    match: str
    verified: bool = True  # False: adapter under investigation, score not yet trusted


SYSTEMS = [
    System("ours", (str(RUST_BIN), "--library", "ours"), "exact-variant"),
    # Lucene variant of ours, added after seeing SciFact test results (plan section 6).
    System("ours-lucene", (str(RUST_BIN), "--library", "ours-lucene"), "variant"),
    System("bm25-crate", (str(RUST_BIN), "--library", "bm25"), "variant"),
    System("bm25x", (str(RUST_BIN), "--library", "bm25x"), "approximate"),
    System("bm25x-1thread", (str(RUST_BIN), "--library", "bm25x1thread"), "approximate"),
    # Tantivy fixes k1 = 1.2, b = 0.75: only runs in matched-k1.2-b0.75 (plan section 9).
    System("tantivy", (str(RUST_BIN), "--library", "tantivy"), "variant"),
    System(
        "rank-bm25",
        (str(PY), str(PY_ADAPTER), "--library", "rank-bm25"),
        "exact-variant",
    ),
    System(
        "bm25-rs",
        (str(PY_BM25RS), str(PY_ADAPTER), "--library", "bm25-rs"),
        "exact-variant",
    ),
    System("bm25s", (str(PY), str(PY_ADAPTER), "--library", "bm25s"), "variant"),
    System("bm25s-numba", (str(PY), str(PY_ADAPTER), "--library", "bm25s-numba"), "variant"),
    System("bm25-golang", (str(GO_BIN), "--library", "bm25-golang"), "variant"),
    System("okapibm25", ("node", str(NODE_ADAPTER), "--library", "okapibm25"), "variant"),
    System(
        "wink-bm25-text-search",
        ("node", str(NODE_ADAPTER), "--library", "wink-bm25-text-search"),
        "variant",
    ),
    System("lunr", ("node", str(NODE_ADAPTER), "--library", "lunr"), "variant"),
    System(
        "fast-bm25",
        ("node", str(NODE_ADAPTER), "--library", "fast-bm25"),
        "approximate",
    ),
    System(
        "minisearch",
        ("node", str(NODE_ADAPTER), "--library", "minisearch"),
        "approximate",
    ),
    System("orama", ("node", str(NODE_ADAPTER), "--library", "orama"), "approximate", False),
]


def log(message: str) -> None:
    """Progress line to stderr with a timestamp."""
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] {message}",
        file=sys.stderr,
        flush=True,
    )


def build_all() -> None:
    """Release builds of every adapter; raises if any build fails."""
    run = lambda cmd, cwd: subprocess.run(cmd, cwd=cwd, check=True)  # noqa: E731
    run(["cargo", "build", "--release", "-q", "-p", "ferrum-ir-bm25"], REPO_ROOT)
    run(["cargo", "build", "--release", "-q"], REPO_ROOT / "compare" / "rust")
    run(
        ["go", "build", "-trimpath", "-o", "bin/compare-go", "."],
        REPO_ROOT / "compare" / "go",
    )


def ensure_tokens(dataset: str, split: str) -> tuple[Path, Path]:
    """Write simple-v1 token files for the corpus and queries with our tokenizer CLI."""
    out = DATA_DIR / "compare" / dataset
    out.mkdir(parents=True, exist_ok=True)
    pairs = [
        (DATA_DIR / dataset / "corpus.jsonl", out / "tokens.corpus.jsonl"),
        (
            DATA_DIR / dataset / f"queries.{split}.jsonl",
            out / f"tokens.queries.{split}.jsonl",
        ),
    ]
    for source, target in pairs:
        if not target.exists():
            subprocess.run(
                [
                    str(REPO_ROOT / "target/release/bm25"),
                    "tokenize",
                    "--input",
                    str(source),
                    "--out",
                    str(target),
                ],
                check=True,
            )
    return pairs[0][1], pairs[1][1]


def adapter_args(corpus: Path, queries: Path, out: Path, mode: str) -> list[str]:
    """Flags shared by every adapter (docs/formats.md section 7)."""
    return [
        "--mode",
        mode,
        "--corpus",
        str(corpus),
        "--queries",
        str(queries),
        "--out",
        str(out),
    ]


def run_process(cmd: list[str], timeout: float) -> tuple[int | None, str]:
    """Run one adapter process single-threaded; returns (exit code or None on timeout, stderr)."""
    try:
        done = subprocess.run(
            cmd,
            env={**os.environ, **SINGLE_THREAD_ENV},
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return done.returncode, done.stderr.strip()


def peak_rss_mb(cmd: list[str], timeout: float) -> float | None:
    """Peak resident memory of a process in MB, from macOS /usr/bin/time -l."""
    code, stderr = run_process(["/usr/bin/time", "-l", *cmd], timeout)
    match = re.search(r"(\d+)\s+maximum resident set size", stderr)
    if code != 0 or not match:
        return None
    return int(match.group(1)) / 1e6  # bytes on macOS


def git_state() -> dict[str, Any]:
    """Current commit and whether tracked files differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def project_seconds(
    system: System, inputs: list[str], out: Path, passes: int, builds: int
) -> float | None:
    """Estimate a full timing run from a 5-query probe; None if the probe fails.

    Estimate = builds x build time + (1 + passes) x queries x median latency + 200 x overhead.
    """
    queries_path = Path(inputs[inputs.index("--queries") + 1])
    lines = [line for line in queries_path.read_text(encoding="utf-8").splitlines() if line]
    probe_queries = out.with_name(out.stem + ".probe-queries.jsonl")
    probe_queries.write_text("\n".join(lines[:5]) + "\n", encoding="utf-8")
    probe_inputs = list(inputs)
    probe_inputs[probe_inputs.index("--queries") + 1] = str(probe_queries)
    probe_out = out.with_name(out.stem + ".probe.jsonl")
    code, _ = run_process(
        [
            *system.command,
            *probe_inputs,
            "--out",
            str(probe_out),
            "--timed-passes",
            "1",
            "--build-repeats",
            "1",
        ],
        REDUCED_BUDGET_S,
    )
    if code != 0:
        return None
    meta = json.loads(probe_out.with_suffix(".meta.json").read_text())
    latencies = [json.loads(line)["latency_us"] for line in probe_out.read_text().splitlines()]
    per_query_s = statistics.median(latencies) / 1e6
    return (
        builds * meta["index_build_ms"] / 1e3
        + (1 + passes) * len(lines) * per_query_s
        + 200 * meta["overhead_us"] / 1e6
    )


def skip_as_timeout(
    system: System, inputs: list[str], out: Path, passes: int, builds: int
) -> dict[str, Any]:
    """Record a system as a timeout from its 5-query probe estimate, without timing it.

    Reuses a probe saved in the run folder; otherwise runs the probe now.
    """
    probe_out = out.with_name(out.stem + ".probe.jsonl")
    queries_path = Path(inputs[inputs.index("--queries") + 1])
    if probe_out.with_suffix(".meta.json").exists():
        meta = json.loads(probe_out.with_suffix(".meta.json").read_text())
        latencies = [json.loads(line)["latency_us"] for line in probe_out.read_text().splitlines()]
        num_queries = sum(
            1 for line in queries_path.read_text(encoding="utf-8").splitlines() if line
        )
        projected = (
            builds * meta["index_build_ms"] / 1e3
            + (1 + passes) * num_queries * statistics.median(latencies) / 1e6
            + 200 * meta["overhead_us"] / 1e6
        )
    else:
        projected = project_seconds(system, inputs, out, passes, builds)
    record: dict[str, Any] = {
        "system": system.name,
        "match": system.match,
        "notes": [],
        **git_state(),
        "seconds": "",
    }
    if projected is None:
        record.update(status="timeout", error="skipped by decision; probe failed, no estimate")
        return record
    record.update(
        status="timeout",
        projected_seconds=round(projected, 1),
        error=(
            f"not run (owner decision): ESTIMATE {projected / 60:.0f} min for warm-up + "
            f"{passes} timed passes + overhead probe, from a 5-query probe"
        ),
    )
    return record


def run_timing(
    system: System, inputs: list[str], out: Path, passes: int, builds: int
) -> dict[str, Any]:
    """Timing run for one system (fewer repeats or a projected timeout if over budget).

    A 5-query probe first estimates the run time, so hopeless runs are not started.
    """
    record: dict[str, Any] = {
        "system": system.name,
        "match": system.match,
        "notes": [],
        **git_state(),
    }
    timing = [*system.command, *inputs, "--out", str(out)]
    started = time.monotonic()
    projected = project_seconds(system, inputs, out, passes, builds)
    if projected is not None:
        record["projected_seconds"] = round(projected, 1)
        one_pass = projected * 2 / (1 + passes)  # warm-up + 1 timed pass
        if one_pass > REDUCED_BUDGET_S:
            record.update(
                status="timeout",
                seconds=round(time.monotonic() - started, 1),
                error=f"projected {one_pass / 3600:.1f} h for 1 timed pass (5-query probe)",
            )
            return record
        if projected > FULL_BUDGET_S:
            log(f"{system.name}: projected {projected / 60:.0f} min; using 1 timed pass")
            record["notes"].append("reduced repeats: 1 timed pass, 1 build (projected over budget)")
            passes, builds = 1, 1
    code, stderr = run_process(
        [*timing, "--timed-passes", str(passes), "--build-repeats", str(builds)],
        FULL_BUDGET_S if passes > 1 else REDUCED_BUDGET_S,
    )
    if code is None and passes > 1:
        log(f"{system.name}: over {FULL_BUDGET_S // 60} min; retrying with 1 timed pass")
        record["notes"].append("reduced repeats: 1 timed pass, 1 build")
        code, stderr = run_process(
            [*timing, "--timed-passes", "1", "--build-repeats", "1"], REDUCED_BUDGET_S
        )
    record["seconds"] = round(time.monotonic() - started, 1)
    if code is None:
        record.update(status="timeout", error=f"over {REDUCED_BUDGET_S // 3600} h with 1 pass")
    elif code != 0:
        record.update(status="failed", error=f"exit {code}: {stderr[-500:]}")
    else:
        record["timing_done"] = True
    return record


def run_memory(system: System, inputs: list[str], out: Path, record: dict[str, Any]) -> None:
    """Peak-memory runs (full and load-only, MEMORY_REPEATS each); updates `record`."""
    memory_out = out.with_name(out.stem + ".memory.jsonl")
    memory_cmd = [*system.command, *inputs, "--out", str(memory_out)]
    repeats = MEMORY_REPEATS
    if any(note.startswith("reduced repeats") for note in record["notes"]):
        repeats = 1  # a slow system: one memory run, not five
        record["notes"].append("1 memory run instead of 5")
    full = [peak_rss_mb([*memory_cmd, "--memory-run"], REDUCED_BUDGET_S) for _ in range(repeats)]
    load = [peak_rss_mb([*memory_cmd, "--load-only"], REDUCED_BUDGET_S) for _ in range(repeats)]
    record.update(peak_full_mb=full, peak_load_only_mb=load)
    if None in full or None in load:
        record["notes"].append("memory measurement failed")
    else:
        deltas = [f - lo for f, lo in zip(full, load, strict=True)]
        record.update(
            peak_mem_mb=round(statistics.median(deltas), 1),
            peak_mem_min_mb=round(min(deltas), 1),
            peak_mem_max_mb=round(max(deltas), 1),
        )
    record["memory_done"] = True
    if not system.verified:
        record["status"] = "unverified"
    else:
        record["status"] = "approximate" if system.match == "approximate" else "ok"


def resume_record(system: System, saved: dict[str, Any] | None, out: Path) -> dict[str, Any] | None:
    """What an earlier session already finished for this system, if anything.

    Records saved before step flags existed count as complete. A run file plus meta
    without a record means the timing run finished but the session stopped later.
    """
    if saved is not None:
        if "timing_done" not in saved and saved.get("status"):
            saved.update(timing_done=True, memory_done=True)
        return saved
    if out.with_suffix(".meta.json").exists():
        return {
            "system": system.name,
            "match": system.match,
            "notes": ["timing run finished in an earlier session; duration not recorded"],
            "seconds": "",
            "timing_done": True,
        }
    return None


TANTIVY_SCALE = 2.2  # Tantivy keeps (1 + k1) = 2.2 in its scores; bm25s/Lucene do not
TANTIVY_CHECK_BIN = REPO_ROOT / "compare" / "rust" / "target" / "release" / "tantivy-check"


def check_tantivy(
    runs: dict[str, dict[str, dict[str, Any]]], out_dir: Path, args: argparse.Namespace
) -> None:
    """Run tantivy-check and explain every top-10 difference between Tantivy and bm25s.

    Writes tantivy_check.csv (per query) and tantivy_check_summary.json to out_dir.
    """
    corpus = DATA_DIR / "compare" / args.dataset / "tokens.corpus.jsonl"
    queries = DATA_DIR / "compare" / args.dataset / f"tokens.queries.{args.split}.jsonl"
    check_csv = out_dir / "tantivy_check.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        [
            str(TANTIVY_CHECK_BIN),
            "--corpus",
            str(corpus),
            "--queries",
            str(queries),
            "--out",
            str(check_csv),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    log(f"tantivy-check: {done.stderr.strip()}")
    with check_csv.open(encoding="utf-8", newline="") as f:
        rows = {row["query_id"]: row for row in csv.DictReader(f)}
    summary: dict[str, Any] = {
        "queries": len(rows),
        "max_abs_tantivy_vs_quantized_recompute": max(
            float(r["max_abs_tantivy_vs_quantized"]) for r in rows.values()
        ),
        "top100_identical_to_exhaustive": sum(
            r["top100_identical_to_exhaustive"] == "true" for r in rows.values()
        ),
        "top100_same_set_as_exhaustive": sum(
            r["top100_same_set_as_exhaustive"] == "true" for r in rows.values()
        ),
        # For queries whose top-100 set differs: the largest distance of a differing
        # document's score from the cutoff score (near 0 = a tie at the cutoff).
        "max_cutoff_gap_where_sets_differ": max(
            (
                float(r["max_cutoff_gap"])
                for r in rows.values()
                if r["top100_same_set_as_exhaustive"] != "true"
            ),
            default=0.0,
        ),
    }
    if "bm25s" in runs:
        differ = explained = exact_matches_bm25s = 0
        for query_id, row in rows.items():
            scores, _, _ = apply_ranking_rules(
                query_id, runs["bm25s"].get(query_id, {}).get("hits", [])
            )
            bm25s_top10 = ranked_ids(scores)[:10]
            exact_matches_bm25s += row["exact_top10"].split() == bm25s_top10
            if row["tantivy_top10"].split() != bm25s_top10:
                differ += 1
                # Explained: Tantivy = quantized recompute, and exact-length recompute = bm25s.
                explained += (
                    row["tantivy_top10"] == row["quantized_top10"]
                    and row["exact_top10"].split() == bm25s_top10
                )
        summary.update(
            top10_differs_from_bm25s=differ,
            top10_differences_explained_by_quantization=explained,
            exact_length_recompute_top10_equals_bm25s=exact_matches_bm25s,
        )
    write_json(out_dir / "tantivy_check_summary.json", summary)


def runtime_versions() -> dict[str, str]:
    """Versions of every runtime involved, from the tools themselves."""

    def out(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"

    return {
        "rustc": out(["rustc", "--version"]),
        "go": out(["go", "version"]),
        "node": out(["node", "--version"]),
        "python": platform.python_version(),
        "python_bm25rs_venv": out([str(PY_BM25RS), "--version"]),
    }


def summarise(
    systems: list[System],
    records: dict[str, dict[str, Any]],
    run_dir: Path,
    args: argparse.Namespace,
) -> None:
    """Score every finished run and write the result files."""
    qrels = read_qrels(DATA_DIR / args.dataset / f"qrels.{args.split}.tsv")
    out_dir = EXPERIMENTS_DIR / "bm25-compare" / args.dataset / args.label
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    runs: dict[str, dict[str, dict[str, Any]]] = {}
    rows = []
    for system in systems:
        record = records[system.name]
        row: dict[str, Any] = {
            "system": system.name,
            "library": "",
            "runtime": "",
            "mode": args.mode,
            "dataset": args.dataset,
            "split": args.split,
            "status": record["status"],
            "num_queries": "",
            "ndcg@10": "",
            "recall@10": "",
            "p50_ms": "",
            "p95_ms": "",
            "p50_pass_min_ms": "",
            "p50_pass_max_ms": "",
            "p95_pass_min_ms": "",
            "p95_pass_max_ms": "",
            "index_ms": "",
            "peak_mem_mb": record.get("peak_mem_mb", ""),
            "peak_mem_min_mb": record.get("peak_mem_min_mb", ""),
            "peak_mem_max_mb": record.get("peak_mem_max_mb", ""),
            "overhead_us": "",
            "dropped_identical": "",
            "dropped_nonpositive": "",
            "notes": "; ".join(record["notes"] + ([record["error"]] if "error" in record else [])),
        }
        run_path = run_dir / f"{system.name}.jsonl"
        if record["status"] in SCORED_STATUSES:
            meta = json.loads(run_path.with_suffix(".meta.json").read_text())
            run = load_run(run_path)
            runs[system.name] = run
            metrics, identical, nonpositive = score_comparison_run(run, qrels)
            per_query[system.name] = metrics
            latencies_ms = np.array([line["latency_us"] for line in run.values()]) / 1e3
            # Pass-to-pass spread: p50 and p95 over queries, computed separately for each pass.
            by_pass = np.array([line["latency_runs_us"] for line in run.values()]).T / 1e3
            pass_p50 = np.percentile(by_pass, 50, axis=1)
            pass_p95 = np.percentile(by_pass, 95, axis=1)
            row.update(
                library=f"{meta['library']} {meta['library_version']}",
                runtime=meta["runtime"],
                num_queries=len(metrics),
                **{
                    "ndcg@10": round(float(np.mean([m["ndcg@10"] for m in metrics.values()])), 4),
                    "recall@10": round(
                        float(np.mean([m["recall@10"] for m in metrics.values()])), 4
                    ),
                },
                p50_ms=round(float(np.percentile(latencies_ms, 50)), 4),
                p95_ms=round(float(np.percentile(latencies_ms, 95)), 4),
                p50_pass_min_ms=round(float(pass_p50.min()), 4),
                p50_pass_max_ms=round(float(pass_p50.max()), 4),
                p95_pass_min_ms=round(float(pass_p95.min()), 4),
                p95_pass_max_ms=round(float(pass_p95.max()), 4),
                index_ms=round(meta["index_build_ms"], 1),
                overhead_us=round(meta["overhead_us"], 2),
                dropped_identical=identical,
                dropped_nonpositive=nonpositive,
                notes="; ".join([*meta["notes"], *[n for n in [row["notes"]] if n]]),
            )
        rows.append(row)

    write_csv(out_dir / "results.csv", rows)
    write_csv(
        out_dir / "per_query.csv",
        [
            {"system": s, "query_id": q, **{k: round(v, 6) for k, v in m.items()}}
            for s, queries in per_query.items()
            for q, m in queries.items()
        ],
    )
    if "ours" in per_query:
        write_csv(out_dir / "significance.csv", comparison_significance(per_query, "ours"))
    # Okapi-epsilon libraries are checked against rank_bm25; Lucene ones against bm25s.
    if "tantivy" in runs:
        check_tantivy(runs, out_dir, args)
    references = [ref for ref in ("rank-bm25", "bm25s") if ref in runs]
    if references:
        write_csv(
            out_dir / "score_check.csv",
            [
                {
                    "system": s,
                    "reference": ref,
                    "score_divided_by": TANTIVY_SCALE if s == "tantivy" else 1,
                    **score_agreement(
                        run, runs[ref], scale=TANTIVY_SCALE if s == "tantivy" else 1.0
                    ),
                }
                for ref in references
                for s, run in runs.items()
            ],
        )
    write_csv(
        out_dir / "status.csv",
        [
            {
                k: records[s.name].get(k, "")
                for k in (
                    "system",
                    "match",
                    "status",
                    "seconds",
                    "projected_seconds",
                    "git_commit",
                    "git_dirty",
                    "error",
                )
            }
            for s in systems
        ],
    )
    write_json(
        out_dir / "env.json",
        {
            **args.environment,
            "runtimes": runtime_versions(),
            "run_id": args.run_id,
            "single_thread_env": SINGLE_THREAD_ENV,
            "k1": args.k1,
            "b": args.b,
            "timed_passes": args.timed_passes,
            "build_repeats": args.build_repeats,
            "memory_repeats": MEMORY_REPEATS,
        },
    )
    log(f"wrote {out_dir.relative_to(REPO_ROOT)}/")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset",
        default="scifact",
        choices=["scifact", "nfcorpus", "fiqa", "arguana"],
    )
    parser.add_argument("--mode", default="matched", choices=["matched"])
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--split", default="test")
    parser.add_argument("--systems", nargs="*", help="subset of systems (default: all)")
    parser.add_argument("--timed-passes", type=int, default=5)
    parser.add_argument("--build-repeats", type=int, default=3)
    parser.add_argument("--resume", metavar="RUN_ID", help="finish or extend a run in .cache/")
    parser.add_argument("--redo", nargs="*", default=[], help="with --resume: rerun these systems")
    parser.add_argument(
        "--skip-timeout",
        nargs="*",
        default=[],
        metavar="SYSTEM",
        help="record these systems as timeouts from their 5-query probe estimate, without running",
    )
    args = parser.parse_args()
    args.run_id = args.resume or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # Output folder: "matched" at the stage-1 setting, else e.g. "matched-k1.2-b0.75".
    args.label = (
        args.mode if (args.k1, args.b) == (1.5, 0.75) else f"{args.mode}-k{args.k1:g}-b{args.b:g}"
    )
    run_dir = CACHE_DIR / args.dataset / args.label / "runs" / args.run_id
    if args.resume and not run_dir.is_dir():
        sys.exit(f"no cached run {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    env_path = run_dir / "environment.json"
    if env_path.exists():  # keep the environment of the run's first session
        args.environment = json.loads(env_path.read_text())
    else:
        args.environment = env.capture(REPO_ROOT)  # before any output is written
        write_json(env_path, args.environment)

    # Tantivy's k1 and b are fixed, so by default it only runs at k1 = 1.2, b = 0.75.
    default = [s for s in SYSTEMS if s.name != "tantivy" or (args.k1, args.b) == (1.2, 0.75)]
    systems = [s for s in SYSTEMS if s.name in args.systems] if args.systems else default
    log("building adapters (release)")
    build_all()
    corpus, queries = ensure_tokens(args.dataset, args.split)
    inputs = adapter_args(corpus, queries, run_dir / "unused", args.mode)[:-2]  # without --out
    inputs += ["--k1", f"{args.k1:g}", "--b", f"{args.b:g}"]

    status_path = run_dir / "status.json"
    saved = json.loads(status_path.read_text()) if status_path.exists() else {}
    for record in saved.values():  # records from before per-system commits: the run's commit
        record.setdefault("git_commit", args.environment.get("git_commit"))
        record.setdefault("git_dirty", args.environment.get("git_dirty"))
    for name in args.redo:  # forget earlier results so the system runs again
        saved.pop(name, None)
        for stale in run_dir.glob(f"{name}.*"):
            stale.unlink()
    records: dict[str, dict[str, Any]] = {}
    for system in systems:
        out = run_dir / f"{system.name}.jsonl"
        record = resume_record(system, saved.get(system.name), out)
        if system.name in args.skip_timeout:
            log(f"{system.name}: recorded as timeout from its probe estimate (not run)")
            record = skip_as_timeout(system, inputs, out, args.timed_passes, args.build_repeats)
            records[system.name] = record
            write_json(status_path, {**saved, **records})
            continue
        if record is None or not record.get("timing_done") and "status" not in record:
            log(f"{system.name}: timing run")
            record = run_timing(system, inputs, out, args.timed_passes, args.build_repeats)
            records[system.name] = record
            write_json(status_path, {**saved, **records})
        if record.get("timing_done") and not record.get("memory_done"):
            log(f"{system.name}: memory runs")
            run_memory(system, inputs, out, record)
        else:
            log(f"{system.name}: already done ({record.get('status')})")
        records[system.name] = record
        write_json(status_path, {**saved, **records})
        log(f"{system.name}: {record['status']}")
    # Summarise every system this run has a record for, not only the ones just run.
    all_records = {**saved, **records}
    summarised = [s for s in SYSTEMS if s.name in all_records]
    for s in summarised:
        resume_record(s, all_records[s.name], run_dir / f"{s.name}.jsonl")
    summarise(summarised, all_records, run_dir, args)


if __name__ == "__main__":
    main()
