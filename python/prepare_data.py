"""Download BEIR SciFact and write it into data/scifact/ in the shared format.

Produces corpus.jsonl, queries.<split>.jsonl, qrels.<split>.tsv and
manifest.json as defined in docs/formats.md section 2. The zip is cached in
data/downloads/ and its SHA-256 recorded, so reruns are offline and auditable.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from ferrum.files import DATA_DIR, write_json, write_jsonl

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SPLITS = ("train", "test")


def download(url: str, dest: Path) -> Path:
    """Download url to dest unless it already exists; returns dest."""
    if dest.exists():
        print(f"using cached {dest}", file=sys.stderr)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    print(f"downloading {url}", file=sys.stderr)
    urllib.request.urlretrieve(url, partial)
    partial.rename(dest)
    return dest


def sha256(path: Path) -> str:
    """Hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl_member(zf: zipfile.ZipFile, name: str) -> list[dict]:
    """Parse one JSONL file inside the zip without extracting it to disk."""
    with zf.open(name) as f:
        return [json.loads(line) for line in io.TextIOWrapper(f, encoding="utf-8") if line.strip()]


def _qrels_member(zf: zipfile.ZipFile, name: str) -> list[tuple[str, str, int]]:
    """Parse a BEIR qrels TSV (query-id, corpus-id, score) inside the zip."""
    with zf.open(name) as f:
        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t")
        return [(r["query-id"], r["corpus-id"], int(r["score"])) for r in reader]


def prepare(data_dir: Path = DATA_DIR) -> Path:
    """Download SciFact and write the normalised files; returns the output folder.

    Queries per split keep BEIR's order and include only queries with qrels.
    """
    zip_path = download(URL, data_dir / "downloads" / "scifact.zip")
    out = data_dir / "scifact"
    counts: dict[str, int] = {}

    with zipfile.ZipFile(zip_path) as zf:
        corpus = _jsonl_member(zf, "scifact/corpus.jsonl")
        counts["corpus.jsonl"] = write_jsonl(
            out / "corpus.jsonl",
            ({"id": d["_id"], "title": d.get("title", ""), "text": d["text"]} for d in corpus),
        )
        queries = _jsonl_member(zf, "scifact/queries.jsonl")
        for split in SPLITS:
            qrels = _qrels_member(zf, f"scifact/qrels/{split}.tsv")
            judged = {query_id for query_id, _, _ in qrels}
            counts[f"queries.{split}.jsonl"] = write_jsonl(
                out / f"queries.{split}.jsonl",
                ({"id": q["_id"], "text": q["text"]} for q in queries if q["_id"] in judged),
            )
            with (out / f"qrels.{split}.tsv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(["query_id", "doc_id", "relevance"])
                writer.writerows(qrels)
            counts[f"qrels.{split}.tsv"] = len(qrels)

    write_json(
        out / "manifest.json",
        {
            "source_url": URL,
            "zip_sha256": sha256(zip_path),
            "counts": counts,
            "prepared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    print(f"wrote {out}: {counts}", file=sys.stderr)
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    prepare(args.data_dir)


if __name__ == "__main__":
    main()
