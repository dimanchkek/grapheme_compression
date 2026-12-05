"""Every number in the paper is recomputed from the stored JSONL.

This is the reproducibility contract: if these tests pass, a reader without a
GPU can regenerate the tables in the notebook and check them against README.md.
"""

from __future__ import annotations

import statistics

import pytest
from scipy import stats

from codec import config
from eval import harness

METHODS = ("echo", "ngram", "dictionary", "pilot-lora", "pilot-full")


@pytest.fixture(scope="module")
def records():
    return harness.read_records(config.RESULTS_DIR / "eval_models.jsonl")


@pytest.fixture(scope="module")
def by_doc(records):
    table: dict[str, dict] = {}
    for record in records:
        table.setdefault(record.doc_id, {})[record.method] = record
    return table


def macro(by_doc: dict, method: str, column: str) -> float:
    per_genre: dict[str, list[float]] = {}
    for methods in by_doc.values():
        record = methods[method]
        per_genre.setdefault(record.genre, []).append(record.metrics[column])
    return statistics.mean(statistics.mean(v) for v in per_genre.values())


def test_every_method_covers_the_same_163_documents(by_doc):
    assert len(by_doc) == 163
    for method in METHODS:
        assert sum(1 for methods in by_doc.values() if method in methods) == 163


@pytest.mark.parametrize(
    "method,cer",
    [
        ("echo", 0.320),
        ("ngram", 0.267),
        ("dictionary", 0.131),
        ("pilot-lora", 0.129),
        ("pilot-full", 0.126),
    ],
)
def test_macro_cer(by_doc, method, cer):
    assert macro(by_doc, method, "cer") == pytest.approx(cer, abs=2e-3)


def test_median_cer(by_doc):
    lora = [v["pilot-lora"].metrics["cer"] for v in by_doc.values()]
    full = [v["pilot-full"].metrics["cer"] for v in by_doc.values()]
    assert statistics.median(lora) == pytest.approx(0.121, abs=1e-3)
    assert statistics.median(full) == pytest.approx(0.098, abs=1e-3)


def test_paired_wilcoxon_lora_vs_full(by_doc):
    lora = [v["pilot-lora"].metrics["cer"] for v in by_doc.values()]
    full = [v["pilot-full"].metrics["cer"] for v in by_doc.values()]
    statistic, p_value = stats.wilcoxon(lora, full)
    assert statistic == pytest.approx(1922.0, abs=1e-6)
    assert p_value < 1e-10
    deltas = [a - b for a, b in zip(lora, full)]
    assert statistics.median(deltas) == pytest.approx(0.020, abs=1e-9)
    assert sum(1 for d in deltas if d < 0) == 25
    assert sum(1 for d in deltas if d > 0) == 130
    assert sum(1 for d in deltas if d == 0) == 8


def test_chrf_and_wer(by_doc):
    assert macro(by_doc, "pilot-lora", "chrf") == pytest.approx(0.757, abs=1e-3)
    assert macro(by_doc, "pilot-full", "chrf") == pytest.approx(0.791, abs=1e-3)
    assert macro(by_doc, "pilot-lora", "wer") == pytest.approx(0.400, abs=1e-3)
    assert macro(by_doc, "pilot-full", "wer") == pytest.approx(0.382, abs=1e-3)


def test_artifacts_match_the_reported_sizes():
    """The size table in §3.2 is read from the files, not hardcoded."""
    adapter = config.CHECKPOINTS_DIR / "pilot-lora" / "adapter_model.safetensors"
    full = config.CHECKPOINTS_DIR / "pilot-full" / "model.safetensors"
    for path, mebibytes in ((adapter, 35.3), (full, 932.0)):
        if not path.exists():
            pytest.skip(f"{path} is not shipped in this checkout")
        assert path.stat().st_size / 2**20 == pytest.approx(mebibytes, abs=0.1)
