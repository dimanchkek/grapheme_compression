"""Reconstruction quality metrics.

The primary metric is CER over the whole reconstructed text, compared with the
same 1500-character reference that every method receives. On top of it:

* ``cer_cons`` / ``cer_vowels`` / ``cer_other`` are CERs over three disjoint
  subsequences (consonants, vowels, everything else). Consonants are never
  deleted by the codec, so a consonant error is a copying error, not lost
  information. Decomposing by subsequence is deliberate: aligning whole texts
  pairs characters across word boundaries and reports fake consonant
  substitutions where a word was merely re-vowelled.
* ``em_norm`` ignores case and punctuation, which L1 keeps but a lenient
  reader would too.
* ``word_alignment`` classifies word forms as copied verbatim, differing only
  in vowels/register, or changed in their consonants — the taxonomy the paper
  quotes (9.3% for LoRA, 7.0% for full fine-tuning).
"""

from __future__ import annotations

import difflib
from collections import Counter

import jiwer
import sacrebleu

from codec import skeletonize

_CHRF = sacrebleu.metrics.CHRF()


def char_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance over characters, divided by reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    if not hypothesis:
        return 1.0
    return float(jiwer.cer(reference, hypothesis))


def consonants(text: str) -> str:
    """Lowercased consonants; vowels and non-letters are dropped."""
    return "".join(
        char.lower()
        for char in text
        if char.isalpha() and not skeletonize.is_vowel(char)
    )


def vowels(text: str) -> str:
    """Lowercased vowels only."""
    return "".join(char.lower() for char in text if skeletonize.is_vowel(char))


def nonletters(text: str) -> str:
    """Spaces, punctuation and digits: everything a policy never deletes."""
    return "".join(char.lower() for char in text if not char.isalpha())


def consonant_error_rate(reference: str, hypothesis: str) -> float:
    return char_error_rate(consonants(reference), consonants(hypothesis))


def vowel_error_rate(reference: str, hypothesis: str) -> float:
    return char_error_rate(vowels(reference), vowels(hypothesis))


def nonletter_error_rate(reference: str, hypothesis: str) -> float:
    return char_error_rate(nonletters(reference), nonletters(hypothesis))


def word_error_rate(reference: str, hypothesis: str) -> float:
    if not reference.split():
        return 0.0 if not hypothesis.split() else 1.0
    if not hypothesis.split():
        return 1.0
    return float(jiwer.wer(reference, hypothesis))


def exact_match(reference: str, hypothesis: str) -> bool:
    return reference == hypothesis


def exact_match_normalized(reference: str, hypothesis: str) -> bool:
    return skeletonize.strip_punctuation(
        reference
    ).lower() == skeletonize.strip_punctuation(hypothesis).lower()


def chrf(reference: str, hypothesis: str) -> float:
    """Character n-gram F-score in [0, 1]; needs no models."""
    if not hypothesis:
        return 0.0
    return _CHRF.sentence_score(hypothesis, [reference]).score / 100.0


def length_delta(reference: str, hypothesis: str) -> float:
    """Relative growth of the hypothesis: ``(len(hyp) - len(ref)) / len(ref)``."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return (len(hypothesis) - len(reference)) / len(reference)


def text_metrics(reference: str, hypothesis: str) -> dict:
    """All model-free metrics for one reconstruction."""
    return {
        "cer": char_error_rate(reference, hypothesis),
        "cer_cons": consonant_error_rate(reference, hypothesis),
        "cer_vowels": vowel_error_rate(reference, hypothesis),
        "cer_other": nonletter_error_rate(reference, hypothesis),
        "wer": word_error_rate(reference, hypothesis),
        "em": exact_match(reference, hypothesis),
        "em_norm": exact_match_normalized(reference, hypothesis),
        "chrf": chrf(reference, hypothesis),
        "length_delta": length_delta(reference, hypothesis),
    }


def word_pairs(reference: str, hypothesis: str):
    """Pair reference words with hypothesis words by consonant skeleton."""
    reference_words = skeletonize.WORD_RE.findall(reference)
    hypothesis_words = skeletonize.WORD_RE.findall(hypothesis)
    matcher = difflib.SequenceMatcher(
        None,
        [consonants(word) for word in reference_words],
        [consonants(word) for word in hypothesis_words],
        autojunk=False,
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("equal", "replace"):
            for offset in range(min(i2 - i1, j2 - j1)):
                yield reference_words[i1 + offset], hypothesis_words[j1 + offset]
        elif tag == "delete":
            for offset in range(i2 - i1):
                yield reference_words[i1 + offset], None


def word_alignment(reference: str, hypothesis: str) -> Counter:
    """Count word forms by the kind of difference they show."""
    counts: Counter = Counter()
    for reference_word, hypothesis_word in word_pairs(reference, hypothesis):
        counts["words"] += 1
        if hypothesis_word is None:
            counts["missing"] += 1
        elif reference_word == hypothesis_word:
            counts["verbatim"] += 1
        elif consonants(reference_word) == consonants(hypothesis_word):
            counts["vowel_case"] += 1
        else:
            counts["consonant"] += 1
    return counts


def repetition_loops(text: str, size: int = 80, times: int = 3) -> bool:
    """True when an 80-character span repeats at least ``times`` times.

    The window is sampled every 10 characters to keep this cheap on 1500-char
    documents. This catches visible degeneracy, not ordinary repeated phrases.
    """
    if len(text) < size * times:
        return False
    counts = Counter(text[i : i + size] for i in range(0, len(text) - size + 1, 10))
    return any(count >= times for count in counts.values())
