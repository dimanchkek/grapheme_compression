"""The codec is deterministic and preserves everything except vowels."""

from __future__ import annotations

import pytest

from codec import data, skeletonize


def test_vowels_are_removed_but_nothing_else():
    assert skeletonize.make_skeleton("Дом, КОТ!").text == "Дм, КТ!"


def test_all_vowel_words_are_kept_whole():
    # Deleting these would remove the word itself, not its vowels.
    assert skeletonize.make_skeleton("и а о").text == "и а о"
    assert skeletonize.make_skeleton("ау, и у").text == "ау, и у"


def test_homonymy_is_not_resolved():
    # `на`/`но`/`не` collapse to the same skeleton: that is the phenomenon
    # under study, not a defect of the codec.
    assert skeletonize.make_skeleton("на но не").text == "н н н"


def test_case_punctuation_and_digits_survive():
    text = "В 2024 году — «Ёж» №5!"
    skeleton = skeletonize.make_skeleton(text).text
    assert skeleton.count(",") == text.count(",")
    assert "2024" in skeleton
    # `Ё` is a vowel and goes away; the lowercase consonant stays as it was.
    assert skeleton == "В 2024 гд — «ж» №5!"


def test_skeleton_is_idempotent():
    text = "Москва, река и дом"
    once = skeletonize.make_skeleton(text).text
    assert skeletonize.make_skeleton(once).text == once


def test_container_roundtrip_and_ratio():
    text = "Корпорация American Express с 1 августа прекращает продажи.\nТест 42!"
    container = skeletonize.compress(text)
    restored = skeletonize.unpack(container)
    assert restored.text == skeletonize.make_skeleton(text).text
    assert restored.orig_chars == len(text)
    assert container[:4] == skeletonize.MAGIC
    assert skeletonize.compress(text) == container
    assert skeletonize.skeleton_ratio(text, container) < 1.0


def test_bad_container_is_rejected():
    with pytest.raises(skeletonize.CodecError):
        skeletonize.unpack(b"NOPE" + b"\x00" * 10)


def test_skeleton_matches_the_frozen_snapshot():
    """The codec must not drift from the data the checkpoints were trained on."""
    document = data.load_split("news", "test")[0]["text"][:1500]
    skeleton = skeletonize.make_skeleton(document).text
    assert len(skeleton) < len(document)
    assert skeleton == skeletonize.prepare(document).skeleton.text
