"""Lossy grapheme codec: L1 vowel deletion plus a zstd container."""

from codec.skeletonize import (
    CodecError,
    Prepared,
    Skeleton,
    compress,
    decompress,
    is_vowel,
    make_skeleton,
    pack,
    prepare,
    skeleton_bytes,
    skeleton_ratio,
    unpack,
)

__all__ = [
    "CodecError",
    "Prepared",
    "Skeleton",
    "compress",
    "decompress",
    "is_vowel",
    "make_skeleton",
    "pack",
    "prepare",
    "skeleton_bytes",
    "skeleton_ratio",
    "unpack",
]
