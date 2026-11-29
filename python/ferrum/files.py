"""File helpers for the JSONL, TSV and JSON formats in docs/formats.md.

Covers reading and writing JSONL rows, loading qrels, and locating the
.meta.json file that sits beside each run file. Paths to the repo, data
and experiments folders are defined here too.
"""

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

Qrels = dict[str, dict[str, int]]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read every non-blank line of a JSONL file as a dict."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows as UTF-8 JSONL, creating parent folders; returns the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(path: Path, data: Any) -> None:
    """Write pretty-printed JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_qrels(path: Path) -> Qrels:
    """Load a qrels.<split>.tsv file into qrels[query_id][doc_id] = relevance."""
    qrels: Qrels = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["relevance"])
    return qrels


def meta_path(run_path: Path) -> Path:
    """Return the metadata path for a run file: x.jsonl -> x.meta.json."""
    return run_path.with_suffix(".meta.json")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dict rows as CSV with columns in the order of the first row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
