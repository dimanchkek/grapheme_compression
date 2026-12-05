#!/usr/bin/env python3
"""Freeze the Taiga snapshot used by every other script.

The parent study keeps two files per genre: a raw snapshot with the text and a
frozen split file with ids only. This project ships a single merged file per
genre (``text`` + ``split``) so that the repository is self-contained, and a
manifest that records the counts and the SHA-256 of each file.

Usage:
    python scripts/prepare_data.py --raw ../text_lossy_compress/data/raw \
        --splits ../text_lossy_compress/splits
    python scripts/prepare_data.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec import config, data  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build(raw_dir: Path, splits_dir: Path, out_dir: Path) -> dict:
    split_manifest = json.loads((splits_dir / "manifest.json").read_text("utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"seed": split_manifest.get("seed", config.SEED), "genres": {}}

    for genre in config.GENRES:
        raw = {row["id"]: row for row in data.read_jsonl(raw_dir / f"{genre}.jsonl")}
        assigned = data.read_jsonl(splits_dir / f"{genre}.jsonl")
        missing = set(raw) - {row["id"] for row in assigned}
        extra = {row["id"] for row in assigned} - set(raw)
        if missing or extra:
            raise SystemExit(
                f"{genre}: splits and raw disagree "
                f"({len(missing)} ids without a split, {len(extra)} unknown ids)"
            )

        # Keep the frozen split order. The evaluation takes a prefix of each
        # split, so row order is part of the protocol: a different order would
        # select a different subset of test documents.
        rows = [
            {
                "id": row["id"],
                "source": raw[row["id"]]["source"],
                "text": raw[row["id"]]["text"],
                "split": row["split"],
            }
            for row in assigned
        ]
        path = out_dir / f"{genre}.jsonl"
        write_jsonl(path, rows)

        counts = {
            split: sum(1 for row in rows if row["split"] == split)
            for split in ("train", "val", "test")
        }
        meta["genres"][genre] = {
            "docs": len(rows),
            **counts,
            "sha256": data.file_sha256(path),
        }
        print(f"{genre}: {len(rows)} docs ({counts})", flush=True)

    meta["total_docs"] = sum(entry["docs"] for entry in meta["genres"].values())
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, default=None, help="directory with <genre>.jsonl raw files"
    )
    parser.add_argument(
        "--splits", type=Path, default=None, help="directory with frozen split files"
    )
    parser.add_argument("--out", type=Path, default=config.DATA_DIR)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    if args.check:
        problems = data.check_snapshot()
        if problems:
            print("snapshot does not match its manifest:")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        meta = data.manifest()
        summary = ", ".join(
            f"{genre} {entry['docs']}" for genre, entry in meta["genres"].items()
        )
        print(
            f"ok: {meta['total_docs']} documents in "
            f"{len(meta['genres'])} genres ({summary})"
        )
        return 0

    if args.raw is None or args.splits is None:
        parser.error("--raw and --splits are required unless --check is used")
    meta = build(args.raw, args.splits, args.out)
    print(f"manifest written, {meta['total_docs']} documents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
