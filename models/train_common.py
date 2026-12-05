"""Shared fine-tuning loop for both adaptation modes.

The only difference between ``train_lora.py`` and ``train_full.py`` is which
weights receive gradients and which learning rate is used; everything else —
pairs, collator, validation, checkpoint layout — is identical, so the two runs
are comparable by construction.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, Trainer, TrainingArguments
from transformers.trainer_callback import TrainerCallback

from codec import config, data, metrics, skeletonize
from models.t5 import NativeTokenizer, T5Restorer, build_pairs


class Collator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        width_in = max(len(item["input_ids"]) for item in features)
        width_out = max(len(item["labels"]) for item in features)

        input_ids = []
        attention = []
        labels = []
        for item in features:
            ids = item["input_ids"]
            target = item["labels"]
            input_ids.append(ids + [self.pad_id] * (width_in - len(ids)))
            attention.append([1] * len(ids) + [0] * (width_in - len(ids)))
            labels.append(target + [-100] * (width_out - len(target)))

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class EpochValidation(TrainerCallback):
    """After each epoch: measure CER on val with the real inference path.

    A validation sample of 20 documents per genre is 96 documents, not 100:
    ``conversation`` has only 16 in its validation split. One genre away from a
    full sample is still a wrong conclusion, so the validation CER is used only
    to pick an epoch, and the published numbers come from the test split.
    """

    def __init__(
        self,
        tokenizer,
        documents,
        out_dir: Path,
        device: str,
        max_chars: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.documents = documents
        self.out_dir = out_dir
        self.device = device
        self.max_chars = max_chars
        self.history: list[dict] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):  # noqa: ANN001
        restorer = T5Restorer(
            model,
            self.tokenizer,
            name="val",
            max_chars=self.max_chars,
            batch_size=8,
            device=self.device,
            max_new_tokens=512,
        )

        started = time.monotonic()
        errors: list[float] = []
        for document in self.documents:
            text = document["text"][: config.EVAL_MAX_CHARS]
            hypothesis = restorer.decode(skeletonize.prepare(text))
            errors.append(metrics.char_error_rate(text, hypothesis))

        epoch = int(round(state.epoch or 0))
        record = {
            "epoch": epoch,
            "val_cer": round(sum(errors) / max(len(errors), 1), 4),
            "val_docs": len(errors),
            "seconds": round(time.monotonic() - started, 1),
        }
        self.history.append(record)
        model.save_pretrained(self.out_dir / f"epoch-{epoch}")
        (self.out_dir / "val_metrics.json").write_text(
            json.dumps(self.history, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[val] {record}", flush=True)
        model.train()


def val_documents(per_genre: int) -> list[dict]:
    documents: list[dict] = []
    for genre in config.GENRES:
        documents.extend(
            {**row, "genre": genre} for row in data.load_split(genre, "val")[:per_genre]
        )
    return documents


def add_common_args(parser, mode: str) -> None:
    parser.add_argument("--model", default="rut5_base", choices=list(config.MODELS))
    parser.add_argument(
        "--mode",
        default=mode,
        choices=["lora", "full"],
        help="adaptation mode; kept so the documented commands work verbatim",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--limit", type=int, default=None, help="documents per genre")
    parser.add_argument("--max-chars", type=int, default=config.TRAIN_MAX_CHARS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--val-docs", type=int, default=20, help="per genre")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--expect-gpu", default=None, help="substring of the device name")
    parser.add_argument("--out", type=Path, default=None)


def train(args) -> int:
    if not data.splits_available():
        print("no data: run `python scripts/prepare_data.py` first")
        return 1

    mode = args.mode
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if args.expect_gpu and args.expect_gpu not in device_name:
        raise SystemExit(
            f"expected a GPU matching {args.expect_gpu!r}, got {device_name!r}; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
        )
    total_gib = (
        torch.cuda.get_device_properties(0).total_memory / 2**30
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"device: {device_name} ({total_gib:.1f} GiB)", flush=True)
    print(f"mode: {mode}", flush=True)

    checkpoint = config.MODELS[args.model]
    out_dir = args.out or (config.CHECKPOINTS_DIR / f"{args.model}-{mode}")
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = NativeTokenizer(checkpoint)
    print(f"tokenizer: native, {tokenizer.vocab_size} pieces", flush=True)

    texts: list[str] = []
    for genre in config.GENRES:
        rows = data.load_split(genre, "train")
        if args.limit:
            rows = rows[: args.limit]
        texts.extend(row["text"] for row in rows)
    print(f"train documents: {len(texts)}", flush=True)

    pairs = build_pairs(texts, tokenizer, max_chars=args.max_chars)
    print(f"train pairs: {len(pairs)}", flush=True)
    if not pairs:
        print("no training pairs produced")
        return 1

    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    model.config.decoder_start_token_id = tokenizer.pad_id
    model.config.eos_token_id = tokenizer.eos_id
    model.config.pad_token_id = tokenizer.pad_id

    lr = args.lr or (config.LORA_LR if mode == "lora" else config.FULL_LR)

    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=config.LORA_R,
            lora_alpha=config.LORA_ALPHA,
            target_modules=list(config.LORA_TARGETS),
            lora_dropout=config.LORA_DROPOUT,
            bias="none",
            task_type="SEQ_2_SEQ_LM",
        )
        model = get_peft_model(model, lora)
        # With gradient checkpointing the frozen layers would otherwise produce
        # no gradient at all for the LoRA adapters.
        model.enable_input_require_grads()
        model.print_trainable_parameters()

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=pairs,
        data_collator=Collator(tokenizer.pad_id),
        callbacks=[
            EpochValidation(
                tokenizer,
                val_documents(args.val_docs),
                out_dir,
                "cuda" if torch.cuda.is_available() else "cpu",
                config.EVAL_MAX_CHARS,
            )
        ],
    )
    trainer.train()

    model.save_pretrained(out_dir)
    peak_gib = (
        torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    )
    meta = {
        "model": args.model,
        "checkpoint": checkpoint,
        "policy": "L1",
        "rate": 1.0,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "train_documents": len(texts),
        "train_pairs": len(pairs),
        "max_chars": args.max_chars,
        "lora": mode == "lora",
        "lora_r": config.LORA_R if mode == "lora" else None,
        "lora_alpha": config.LORA_ALPHA if mode == "lora" else None,
        "lora_targets": list(config.LORA_TARGETS) if mode == "lora" else None,
        "lr": lr,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer": "native",
        "bf16": use_bf16,
        "seed": args.seed,
        "device": device_name,
        "device_total_gib": round(total_gib, 1),
        "peak_vram_gib": round(peak_gib, 2),
        "pad_id": tokenizer.pad_id,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"peak VRAM: {peak_gib:.2f} GiB")
    print(f"saved to {out_dir}")
    return 0
