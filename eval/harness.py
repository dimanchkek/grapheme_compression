"""Evaluation harness: run a decoder over documents and record per-example results.

Design rules:

* One JSONL record per example, written as soon as it is computed, so a long
  run can be resumed instead of restarted.
* Text metrics are computed inline; everything that can be recomputed from the
  stored text (subsequence CERs, word alignment) stays out of the record to keep
  the file small and the schema stable.
* Every method sees the same prefix of the same document: the evaluation unit
  is fixed in one place (``max_chars``) rather than in each script.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from codec import metrics, skeletonize


@dataclass
class ExampleRecord:
    doc_id: str
    genre: str
    split: str
    method: str
    policy: str
    rate: float
    reference: str
    hypothesis: str
    metrics: dict = field(default_factory=dict)
    encode_seconds: float = 0.0
    decode_seconds: float = 0.0
    peak_mb: float = 0.0
    error: str | None = None

    @property
    def key(self) -> tuple[str, str, str, float]:
        return (self.doc_id, self.method, self.policy, self.rate)


@contextmanager
def _peak_memory():
    tracemalloc.start()
    try:
        yield lambda: tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def existing_keys(path: Path) -> set[tuple[str, str, str, float]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, str, str, float]] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A partially written last line after a crash: ignore it.
                continue
            keys.add(
                (
                    record["doc_id"],
                    record["method"],
                    record["policy"],
                    float(record["rate"]),
                )
            )
    return keys


def run(
    decoder,
    documents,
    *,
    split: str = "test",
    out_path: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
    max_chars: int | None = None,
) -> list[ExampleRecord]:
    """Evaluate ``decoder`` on ``documents`` and return the new records."""
    documents = list(documents)
    if limit is not None:
        documents = documents[:limit]

    def text_of(document: dict) -> str:
        text = document["text"]
        return text[:max_chars] if max_chars else text

    done = existing_keys(out_path) if (out_path and resume) else set()
    records: list[ExampleRecord] = []
    handle = out_path.open("a", encoding="utf-8") if out_path else None

    try:
        for document in documents:
            key = (document["id"], decoder.name, "L1", 1.0)
            if key in done:
                continue

            started = time.perf_counter()
            prepared = skeletonize.prepare(text_of(document))
            encode_seconds = time.perf_counter() - started

            reference = text_of(document)
            error: str | None = None

            with _peak_memory() as peak:
                decode_started = time.perf_counter()
                try:
                    hypothesis = decoder.decode(prepared, reference)
                except Exception as exc:  # a decoder must not kill the run
                    hypothesis = ""
                    error = f"{type(exc).__name__}: {exc}"
                decode_seconds = time.perf_counter() - decode_started
                peak_mb = peak()

            record = ExampleRecord(
                doc_id=document["id"],
                genre=document.get("genre", ""),
                split=split,
                method=decoder.name,
                policy="L1",
                rate=1.0,
                reference=reference,
                hypothesis=hypothesis,
                metrics=metrics.text_metrics(reference, hypothesis),
                encode_seconds=encode_seconds,
                decode_seconds=decode_seconds,
                peak_mb=peak_mb,
                error=error,
            )
            records.append(record)
            if handle is not None:
                handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                handle.flush()

    finally:
        if handle is not None:
            handle.close()

    return records


def read_records(path: Path) -> list[ExampleRecord]:
    records: list[ExampleRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            # Tolerate records written by newer/older schemas: keep known keys.
            known = {field_name for field_name in ExampleRecord.__dataclass_fields__}
            records.append(
                ExampleRecord(**{k: v for k, v in payload.items() if k in known})
            )
    return records


def aggregate(records: list[ExampleRecord]) -> list[dict]:
    """Mean metrics per (genre, method)."""
    groups: dict[tuple, list[ExampleRecord]] = {}
    for record in records:
        groups.setdefault((record.genre, record.method), []).append(record)

    rows: list[dict] = []
    for (genre, method), group in sorted(groups.items()):
        row = {
            "genre": genre,
            "method": method,
            "n": len(group),
            "errors": sum(1 for record in group if record.error),
            "decode_ms": round(
                1000 * sum(record.decode_seconds for record in group) / len(group), 2
            ),
        }
        keys = set().union(*(record.metrics.keys() for record in group))
        for metric in sorted(keys):
            values = [
                record.metrics[metric]
                for record in group
                if isinstance(record.metrics.get(metric), (int, float))
            ]
            if values:
                row[metric] = round(sum(values) / len(values), 4)
        rows.append(row)
    return rows


def macro_mean(rows: list[dict], column: str) -> float:
    """Unweighted mean over genres.

    Weighting by documents would let the largest genre dominate, and the split
    is not balanced (news contributes 50 test documents, conversation 16).
    Genres are the strata of the experiment, so each gets one vote.
    """
    values = [row[column] for row in rows if isinstance(row.get(column), (int, float))]
    return sum(values) / len(values) if values else float("nan")
