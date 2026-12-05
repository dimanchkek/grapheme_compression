"""Dataset access for the frozen Taiga snapshot.

``data/taiga_corpus/<genre>.jsonl`` holds one record per document with the
fields ``id``, ``source``, ``text`` and ``split``. The id is the first 16 hex
digits of the SHA-256 of the normalized text, which makes it a content hash:
the same document always gets the same id, and a corrupted snapshot can be
detected without keeping a second copy of the text.

The snapshot is built once by ``scripts/prepare_data.py`` and then frozen.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from codec import config


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def manifest() -> dict:
    path = config.DATA_DIR / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `python scripts/prepare_data.py` first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def splits_available() -> bool:
    return (config.DATA_DIR / "manifest.json").exists()


def load_split(genre: str, split: str) -> list[dict]:
    """Documents of one genre and split, in the frozen order.

    The order matters: the evaluation takes the first ``EVAL_LIMIT`` documents
    of the split, and the same prefix is used for every method.
    """
    path = config.DATA_DIR / f"{genre}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/prepare_data.py")
    return [row for row in read_jsonl(path) if row["split"] == split]


def documents(genres: tuple[str, ...] | list[str], split: str) -> list[dict]:
    """All genres concatenated, each document tagged with its genre."""
    result: list[dict] = []
    for genre in genres:
        result.extend({**row, "genre": genre} for row in load_split(genre, split))
    return result


def train_sample(max_mb: int) -> list[str]:
    """Training texts spread evenly across genres.

    Taking the first N documents in genre order would fit the restorers on news
    only and silently bias every baseline. The budget is split per genre.
    """
    per_genre = max_mb * 1_000_000 // len(config.GENRES)
    texts: list[str] = []
    for genre in config.GENRES:
        consumed = 0
        for document in load_split(genre, "train"):
            texts.append(document["text"])
            consumed += len(document["text"].encode("utf-8"))
            if consumed >= per_genre:
                break
    return texts


def document_id(text: str) -> str:
    """Content id used by the snapshot."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_snapshot() -> list[str]:
    """Verify the snapshot against its manifest; return the problems found."""
    problems: list[str] = []
    meta = manifest()
    for genre in config.GENRES:
        path = config.DATA_DIR / f"{genre}.jsonl"
        entry = meta["genres"].get(genre)
        if entry is None:
            problems.append(f"{genre}: missing manifest entry")
            continue
        if not path.exists():
            problems.append(f"{genre}: missing {path.name}")
            continue
        if file_sha256(path) != entry["sha256"]:
            problems.append(f"{genre}: sha256 mismatch")
            continue
        rows = read_jsonl(path)
        if len(rows) != entry["docs"]:
            problems.append(f"{genre}: {len(rows)} docs, expected {entry['docs']}")
        for row in rows:
            if document_id(row["text"]) != row["id"]:
                problems.append(f"{genre}: id is not the content hash ({row['id']})")
                break
    return problems
