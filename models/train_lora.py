#!/usr/bin/env python3
"""LoRA fine-tuning of ruT5 for vowel restoration.

Adaptation is confined to low-rank updates in every attention projection
(``q, k, v, o``) and both FFN matrices (``wi, wo``) of the encoder and decoder,
including cross-attention: r = 32, alpha = 64, dropout 0.05, lr 3e-4. That is
9 240 576 trainable parameters out of 253 549 824 (3.64%).

Usage:
    python models/train_lora.py --mode lora
    python models/train_lora.py --mode lora --limit 20 --max-steps 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import train_common  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    train_common.add_common_args(parser, "lora")
    args = parser.parse_args(argv)
    if args.mode != "lora":
        parser.error("train_lora.py only supports --mode lora")
    return train_common.train(args)


if __name__ == "__main__":
    raise SystemExit(main())
