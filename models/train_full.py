#!/usr/bin/env python3
"""Full fine-tuning of ruT5 for vowel restoration.

Every weight is updated (253 549 824 parameters, 100%), lr 5e-5. The training
budget, batch size and chunk length match ``train_lora.py`` so that the two
modes differ only in which weights move.

Usage:
    python models/train_full.py --mode full
    python models/train_full.py --mode full --model rut5_large --epochs 10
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
    train_common.add_common_args(parser, "full")
    args = parser.parse_args(argv)
    if args.mode != "full":
        parser.error("train_full.py only supports --mode full")
    return train_common.train(args)


if __name__ == "__main__":
    raise SystemExit(main())
