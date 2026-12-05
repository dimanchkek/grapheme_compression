"""The frozen snapshot has the counts the experiment protocol assumes."""

from __future__ import annotations

from codec import config, data

EXPECTED = {
    "news": (3571, 3213, 179, 179),
    "fiction": (509, 459, 25, 25),
    "conversation": (310, 278, 16, 16),
    "social": (21514, 19362, 1076, 1076),
    "popular_science": (432, 388, 22, 22),
}


def test_snapshot_is_valid():
    assert data.check_snapshot() == []


def test_counts_match_the_manifest():
    meta = data.manifest()
    assert meta["total_docs"] == 26336
    for genre, (docs, train, val, test) in EXPECTED.items():
        row = meta["genres"][genre]
        assert (row["docs"], row["train"], row["val"], row["test"]) == (
            docs,
            train,
            val,
            test,
        )


def test_test_protocol_has_163_documents():
    total = sum(
        len(data.load_split(genre, "test")[: config.EVAL_LIMIT])
        for genre in config.GENRES
    )
    assert total == 163


def test_ids_are_content_hashes():
    row = data.load_split("conversation", "test")[0]
    assert data.document_id(row["text"]) == row["id"]


def test_split_is_disjoint():
    genre = "news"
    ids = {
        split: {row["id"] for row in data.load_split(genre, split)}
        for split in ("train", "val", "test")
    }
    assert not ids["train"] & ids["test"]
    assert not ids["train"] & ids["val"]
    assert not ids["val"] & ids["test"]


def test_train_sample_is_genre_spread():
    """A news-only fit would silently bias every baseline."""
    sample = set(data.train_sample(1))
    for genre in config.GENRES:
        assert any(
            row["text"] in sample for row in data.load_split(genre, "train")
        ), f"{genre} is missing from the training sample"
    assert len(sample) > len(config.GENRES)
