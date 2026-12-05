#!/usr/bin/env python3
"""Run the decoders on the test split and store per-example records.

Every method is evaluated on the first 1500 characters of the same 163
documents: news 50, fiction 25, conversation 16, social 50, popular_science 22
(the smaller genres contribute all of their test documents). Greedy decoding
only, so the run is deterministic and two modes are comparable.

Tags are either a checkpoint directory name under ``checkpoints/`` or one of
the baselines ``echo``, ``ngram``, ``dictionary``. The baseline restorers must
be fitted first: ``python models/baselines.py --fit``.

Records are appended to one JSONL and an existing (doc_id, method) pair is
skipped, so a crashed run can be resumed and a second invocation of the same
tag does not duplicate anything.

Usage:
    python eval/evaluate.py --tags pilot-lora pilot-full
    python eval/evaluate.py --tags echo ngram dictionary
    python eval/evaluate.py --tags pilot-full --limit 5 --out /tmp/smoke.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec import config, data  # noqa: E402
from eval import harness  # noqa: E402
from models import baselines  # noqa: E402

BASELINE_TAGS = {"echo", "ngram", "dictionary"}


def build_decoder(tag: str, device: str | None):
    if tag in BASELINE_TAGS:
        return baselines.load(tag)
    from models.t5 import load_restorer

    model_dir = config.CHECKPOINTS_DIR / tag
    if not model_dir.exists():
        raise SystemExit(
            f"unknown tag {tag!r}: expected a baseline or {model_dir}"
        )
    return load_restorer(model_dir, name=tag, device=device)


def macro_rows(rows: list[dict], tags: list[str]) -> list[dict]:
    result = []
    for tag in tags:
        subset = [row for row in rows if row["method"] == tag]
        if not subset:
            continue
        row = {"genre": "СРЕДНЕЕ", "method": tag, "n": sum(item["n"] for item in subset)}
        for column in ("cer", "cer_cons", "wer", "em_norm", "chrf", "decode_ms"):
            if any(column in item for item in subset):
                row[column] = round(harness.macro_mean(subset, column), 4)
        result.append(row)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", default=["pilot-lora", "pilot-full"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--genres", nargs="+", default=list(config.GENRES))
    parser.add_argument("--limit", type=int, default=config.EVAL_LIMIT)
    parser.add_argument("--max-chars", type=int, default=config.EVAL_MAX_CHARS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR / "eval_models.jsonl")
    args = parser.parse_args(argv)

    if not data.splits_available():
        print("no data: run `python scripts/prepare_data.py` first")
        return 1

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_name = (
        torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    )
    print(f"device: {device_name}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    for tag in args.tags:
        decoder = build_decoder(tag, device)
        for genre in args.genres:
            harness.run(
                decoder,
                data.documents([genre], args.split),
                split=args.split,
                out_path=args.out,
                limit=args.limit,
                max_chars=args.max_chars,
            )
        print(f"{tag}: done", flush=True)

    records = [
        record
        for record in harness.read_records(args.out)
        if record.method in args.tags and record.split == args.split
    ]
    rows = harness.aggregate(records)
    rows += macro_rows(rows, args.tags)

    columns = ["genre", "method", "n", "cer", "wer", "em_norm", "chrf"]
    columns = [
        column
        for column in columns
        if column in {"genre", "method", "n"} or any(column in row for row in rows)
    ]
    print(" | ".join(f"{column:>12}" for column in columns))
    for row in rows:
        print(" | ".join(f"{str(row.get(column, '')):>12}" for column in columns))

    print(f"\nrecords: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
