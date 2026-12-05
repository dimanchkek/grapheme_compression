"""Non-neural decoders.

``echo`` is the lower bound: it returns the skeleton untouched and measures
what the compression win costs when nothing is restored. The two restorers are
fitted on the train split and cached in ``eval/results/fitted/``:

* the dictionary restorer picks the most frequent word form consistent with a
  skeleton (noisy channel, no context);
* the character n-gram restorer inserts vowels by beam search over a 3-gram
  Markov model built from the same training text.

Neither can restore what the codec removed and the model never sees — but for
L1 that is only the vowels, which is exactly the task.

Usage:
    python models/baselines.py --fit --train-mb 5
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec import config, data, skeletonize  # noqa: E402

_SORTED_VOWELS = tuple(sorted(config.VOWELS))


def _skeleton_key(word: str) -> str:
    """Dictionary key: lowercased skeleton of a word."""
    return "".join(char for char in word.lower() if not skeletonize.is_vowel(char))


def _substitute_words(text: str, lookup) -> str:
    """Replace every Cyrillic run in ``text`` with ``lookup(run)``."""
    out: list[str] = []
    start = 0
    for match in skeletonize.WORD_RE.finditer(text):
        out.append(text[start : match.start()])
        out.append(lookup(match.group()))
        start = match.end()
    out.append(text[start:])
    return "".join(out)


@dataclass(frozen=True)
class OracleDecoder:
    """Evaluation ceiling. Reads the reference, so it is never reported."""

    name: str = "oracle"
    reads_reference: bool = True

    def decode(self, prepared: skeletonize.Prepared, reference: str | None = None) -> str:
        if reference is None:
            raise ValueError("the oracle decoder needs the reference")
        return reference


@dataclass(frozen=True)
class EchoDecoder:
    """Returns the skeleton as-is: the floor of reconstruction quality."""

    name: str = "echo"
    reads_reference: bool = False

    def decode(self, prepared: skeletonize.Prepared, reference: str | None = None) -> str:
        return prepared.skeleton.text


@dataclass
class DictionaryRestorer:
    """Noisy channel: the most frequent word form consistent with the skeleton."""

    name: str = "dictionary"
    vocabulary: dict[str, Counter] = field(default_factory=dict)

    def fit(self, texts) -> "DictionaryRestorer":
        for text in texts:
            for match in skeletonize.WORD_RE.finditer(text):
                form = match.group().lower()
                key = _skeleton_key(form)
                if not key:
                    # All-vowel words are never deleted, so they are not targets.
                    continue
                self.vocabulary.setdefault(key, Counter())[form] += 1
        return self

    def _lookup(self, word: str) -> str:
        candidates = self.vocabulary.get(_skeleton_key(word))
        if not candidates:
            return word
        best = min(candidates.items(), key=lambda item: (-item[1], item[0]))[0]
        if word[:1].isupper():
            return best[:1].upper() + best[1:]
        return best

    def decode(self, prepared: skeletonize.Prepared, reference: str | None = None) -> str:
        return _substitute_words(prepared.skeleton.text, self._lookup)

    @property
    def size(self) -> int:
        return sum(len(forms) for forms in self.vocabulary.values())


@dataclass
class CharNgramRestorer:
    """Character n-gram model used as a constrained decoder.

    Vowels are inserted between skeleton characters by beam search over the
    model's log-probability. Context is limited to the current word, so the
    baseline cannot exploit sentence-level agreement — part of why a neural
    model is expected to win.
    """

    name: str = "ngram"
    order: int = 3
    beam: int = 2
    max_consecutive_vowels: int = 1
    counts: dict[str, Counter] = field(default_factory=dict)
    totals: dict[str, int] = field(default_factory=dict)

    def fit(self, texts, max_chars: int = 2_000_000) -> "CharNgramRestorer":
        consumed = 0
        done = False
        for text in texts:
            text = text.lower()
            consumed += len(text)
            for index in range(len(text)):
                start = max(0, index - self.order + 1)
                context = "^" * (self.order - 1) if index == 0 else text[start:index]
                self.counts.setdefault(context, Counter())[text[index]] += 1
                self.totals[context] = self.totals.get(context, 0) + 1
            if consumed >= max_chars:
                done = True
                break
        if not done and not self.counts:
            raise ValueError("cannot fit an n-gram model on empty text")
        return self

    def _logp(self, context: str, char: str) -> float:
        """Stupid backoff over shorter contexts."""
        penalty = 0.0
        while True:
            table = self.counts.get(context)
            if table:
                observed = table.get(char, 0)
                if observed:
                    return math.log(observed / self.totals[context]) - penalty
            if not context:
                return math.log(1e-6) - penalty
            context = context[1:]
            penalty += 0.7

    def _expansions(self, text: str, score: float) -> list[tuple[str, float]]:
        """Possible sequences of up to ``max_consecutive_vowels`` vowels."""
        cut = self.order - 1
        expansions = [(text, score)]
        frontier = [(text, score)]
        for _ in range(self.max_consecutive_vowels):
            candidates = []
            for prefix, base in frontier:
                context = prefix[-cut:]
                for vowel in _SORTED_VOWELS:
                    candidates.append((prefix + vowel, base + self._logp(context, vowel)))
            candidates.sort(key=lambda item: -item[1])
            # Keep the search cheap: only the most promising vowel runs survive.
            frontier = candidates[:3]
            expansions.extend(frontier)
        return expansions

    def _restore_word(self, word: str) -> str:
        prefix = "^" * (self.order - 1)
        cut = self.order - 1
        beam: list[tuple[str, float]] = [(prefix, 0.0)]

        for char in word:
            candidates: list[tuple[str, float]] = []
            for text, score in beam:
                for expanded, expanded_score in self._expansions(text, score):
                    candidates.append(
                        (
                            expanded + char,
                            expanded_score + self._logp(expanded[-cut:], char),
                        )
                    )
            beam = sorted(candidates, key=lambda item: -item[1])[: self.beam]

        return max(beam, key=lambda item: item[1])[0][len(prefix) :]

    def decode(self, prepared: skeletonize.Prepared, reference: str | None = None) -> str:
        return _substitute_words(prepared.skeleton.text, self._restore_word)


FACTORIES = {
    "dictionary": DictionaryRestorer,
    "ngram": CharNgramRestorer,
}


def cache_path(name: str) -> Path:
    return config.FITTED_DIR / f"{name}.pkl"


def dump_restorer(restorer, path: Path) -> None:
    """Store the fitted state, not the object.

    Pickling the instance ties the file to the import path of the class: a
    model fitted by ``python models/baselines.py`` would be pickled as
    ``__main__.CharNgramRestorer`` and would not load from ``eval/evaluate.py``.
    Keeping the state and the class name separate makes the cache portable.
    """
    payload = {"name": restorer.name, "state": vars(restorer)}
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def load_restorer(path: Path):
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    restorer = FACTORIES[payload["name"]]()
    restorer.__dict__.update(payload["state"])
    return restorer


def load(name: str):
    """Load a fitted restorer from the cache, or explain how to build it."""
    if name == "echo":
        return EchoDecoder()
    if name == "oracle":
        return OracleDecoder()
    if name not in FACTORIES:
        raise KeyError(f"unknown baseline: {name}")
    path = cache_path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `python models/baselines.py --fit` first"
        )
    return load_restorer(path)


def fit(train_mb: int = 5, *, refresh: bool = False) -> dict[str, object]:
    config.FITTED_DIR.mkdir(parents=True, exist_ok=True)
    fitted: dict[str, object] = {}
    for name, factory in FACTORIES.items():
        path = cache_path(name)
        if path.exists() and not refresh:
            fitted[name] = load_restorer(path)
            print(f"{name}: loaded from cache")
            continue
        started = time.monotonic()
        restorer = factory().fit(data.train_sample(train_mb))
        dump_restorer(restorer, path)
        fitted[name] = restorer
        print(f"{name}: fitted in {time.monotonic() - started:.1f}s")
    return fitted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="fit and cache the restorers")
    parser.add_argument("--refresh", action="store_true", help="refit from scratch")
    parser.add_argument("--train-mb", type=int, default=5)
    args = parser.parse_args(argv)

    if args.fit:
        fitted = fit(args.train_mb, refresh=args.refresh)
        for name, restorer in fitted.items():
            print(f"{name}: {config.FITTED_DIR / f'{name}.pkl'}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
