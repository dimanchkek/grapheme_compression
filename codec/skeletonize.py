"""Deterministic L1 codec: delete vowels, keep everything else.

Two rules define the policy, and both matter for what the decoder is asked to
do:

* Only Cyrillic vowels (``а е ё и о у ы э ю я``) are deleted. Case, spaces,
  punctuation, digits and consonants are copied verbatim. ``й``, ``ь`` and
  ``ъ`` are not vowels here.
* A word made only of vowels is kept whole. Deleting it would turn the task
  from "restore vowels" into "restore a deleted word" and would leave double
  spaces in the skeleton. Homonymy of short words (``на``/``но``/``не`` → ``н``)
  is *not* fixed: that is the phenomenon under study, not a defect.

Because the deletion pattern is fully determined by the text, the archive needs
no selection map: the skeleton is enough. The container adds a small header
and compresses the skeleton with zstd.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import zstandard

from codec import config

MAGIC = b"GCL1"
VERSION = 1

#: A word is a maximal run of Cyrillic letters.
WORD_RE = re.compile(r"[А-Яа-яЁё]+")

_STRIP_PUNCT_TABLE: dict[int, None] | None = None


class CodecError(ValueError):
    """Raised when a container is malformed."""


@dataclass(frozen=True)
class Skeleton:
    """Encoded representation of one document."""

    text: str
    orig_chars: int
    meta: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Prepared:
    """Everything the evaluation needs to know about one encoded document."""

    working: str
    skeleton: Skeleton


def is_vowel(char: str) -> bool:
    """Case-insensitive vowel test; `й`, `ь`, `ъ` are not vowels."""
    return char.lower() in config.VOWELS


def collapse_spaces(text: str) -> str:
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return "\n".join(lines)


def _strip_table() -> dict[int, None]:
    """All Unicode punctuation code points, built once on first use."""
    global _STRIP_PUNCT_TABLE
    if _STRIP_PUNCT_TABLE is None:
        _STRIP_PUNCT_TABLE = {
            code: None
            for code in range(0x110000)
            if unicodedata.category(chr(code)).startswith("P")
        }
    return _STRIP_PUNCT_TABLE


def strip_punctuation(text: str) -> str:
    """Remove Unicode punctuation (category ``P*``), then collapse spaces.

    Used only for normalized exact match: L1 keeps punctuation in the archive,
    so scoring it would punish a policy for something it never deleted.
    """
    return collapse_spaces(text.translate(_strip_table()))


def removable_positions(text: str) -> list[int]:
    """Indices of vowels that L1 deletes.

    Vowels of all-vowel words are protected, so ``и`` and ``а`` survive while
    the ``о`` in ``дом`` does not.
    """
    positions: list[int] = []
    for match in WORD_RE.finditer(text):
        word = match.group()
        indices = [i for i in range(match.start(), match.end()) if is_vowel(text[i])]
        if indices and len(indices) < len(word):
            positions.extend(indices)
    return positions


def _apply_removal(text: str, removed: set[int]) -> str:
    return "".join(char for index, char in enumerate(text) if index not in removed)


def prepare(text: str) -> Prepared:
    """Build the skeleton of ``text`` under the L1 policy."""
    removed = set(removable_positions(text))
    skeleton = Skeleton(
        text=_apply_removal(text, removed),
        orig_chars=len(text),
    )
    return Prepared(working=text, skeleton=skeleton)


def make_skeleton(text: str) -> Skeleton:
    return prepare(text).skeleton


# --- Container --------------------------------------------------------------


def _varint(value: int) -> bytes:
    if value < 0:
        raise CodecError("varint cannot encode negatives")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _read_varint(buffer: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if offset >= len(buffer):
            raise CodecError("truncated varint")
        byte = buffer[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, offset
        shift += 7
        if shift > 63:
            raise CodecError("varint too long")


def skeleton_bytes(skeleton: Skeleton) -> bytes:
    """Uncompressed skeleton stream: length prefix followed by UTF-8 bytes."""
    raw = skeleton.text.encode("utf-8")
    return _varint(len(raw)) + raw


def pack(skeleton: Skeleton, *, level: int | None = None) -> bytes:
    """Serialize a skeleton into a self-contained container."""
    compressor = zstandard.ZstdCompressor(level=level or config.ZSTD_LEVEL)
    frame = compressor.compress(skeleton_bytes(skeleton))
    header = (
        MAGIC
        + bytes([VERSION])
        + _varint(skeleton.orig_chars)
        + _varint(len(frame))
    )
    return header + frame


def unpack(container: bytes) -> Skeleton:
    """Deserialize and validate a container."""
    if not container.startswith(MAGIC):
        raise CodecError("bad magic")
    if container[4] != VERSION:
        raise CodecError(f"unsupported version: {container[4]}")
    orig_chars, offset = _read_varint(container, 5)
    frame_len, offset = _read_varint(container, offset)
    frame = container[offset : offset + frame_len]
    if len(frame) != frame_len:
        raise CodecError("truncated container")

    decompressor = zstandard.ZstdDecompressor()
    raw = decompressor.decompress(frame, max_output_size=len(frame) * 512 + 1024)
    length, position = _read_varint(raw, 0)
    text = raw[position : position + length].decode("utf-8")
    if len(text.encode("utf-8")) != length:
        raise CodecError("skeleton length prefix does not match its content")
    return Skeleton(text=text, orig_chars=orig_chars)


def compress(text: str) -> bytes:
    """Convenience wrapper: text -> container bytes."""
    return pack(make_skeleton(text))


def decompress(container: bytes) -> Skeleton:
    return unpack(container)


def skeleton_ratio(original: str, container: bytes) -> float:
    """Compressed size relative to the UTF-8 size of the original text."""
    size = len(original.encode("utf-8"))
    if size == 0:
        raise CodecError("cannot compute a ratio for empty text")
    return len(container) / size
