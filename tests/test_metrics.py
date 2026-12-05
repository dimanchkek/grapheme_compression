"""Metrics are decomposed by subsequence, not by alignment of the whole text."""

from __future__ import annotations

import pytest

from codec import metrics


def test_cer_is_the_jiwer_value():
    assert metrics.char_error_rate("дом", "дым") == pytest.approx(1 / 3)
    assert metrics.char_error_rate("дом", "дом") == 0.0
    assert metrics.char_error_rate("дом", "") == 1.0


def test_vowel_and_consonant_errors_are_separate():
    reference = "корова"
    hypothesis = "карова"  # one vowel wrong, consonants intact
    assert metrics.consonant_error_rate(reference, hypothesis) == 0.0
    assert metrics.vowel_error_rate(reference, hypothesis) == pytest.approx(1 / 3)

    hypothesis = "кобова"  # one consonant wrong
    assert metrics.consonant_error_rate(reference, hypothesis) > 0
    assert metrics.vowel_error_rate(reference, hypothesis) == 0.0


def test_nonletters_cover_spaces_and_punctuation():
    assert metrics.nonletter_error_rate("дом, кот", "дом кот") > 0
    assert metrics.nonletter_error_rate("дом", "дом") == 0.0


def test_normalized_exact_match_ignores_case_and_punctuation():
    assert metrics.exact_match("Дом, кот!", "Дом, кот!")
    assert not metrics.exact_match("Дом, кот!", "дом кот")
    assert metrics.exact_match_normalized("Дом, кот!", "дом кот")


def test_word_alignment_classifies_forms():
    reference = "корова идёт домой"
    hypothesis = "карова идёт дымой"
    counts = metrics.word_alignment(reference, hypothesis)
    assert counts["words"] == 3
    assert counts["vowel_case"] == 2  # корова→карова, домой→дымой
    assert counts["consonant"] == 0
    assert counts["verbatim"] == 1


def test_word_alignment_sees_a_consonant_change():
    counts = metrics.word_alignment("корова", "кобова")
    assert counts["consonant"] == 1
    assert counts["vowel_case"] == 0


def test_repetition_loop_detector():
    block = "abcdefghij" * 8
    assert metrics.repetition_loops(block * 3)
    assert not metrics.repetition_loops("Короткий нормальный текст.")


def test_length_delta_signs():
    assert metrics.length_delta("дом", "домик") > 0
    assert metrics.length_delta("домик", "дом") < 0
    assert metrics.length_delta("дом", "дом") == 0.0
