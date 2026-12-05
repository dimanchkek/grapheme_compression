"""T5 reconstruction: tokenizer adapter, training pairs and greedy inference.

The published checkpoints use the *native* ruT5 vocabulary (30 000 pieces for
base). An adapted SentencePiece model fitted on skeletons is a separate
ablation and is not used here: ``resize_token_embeddings`` on these checkpoints
ties the output head to the embeddings, whose scale is far larger, and the
logits explode.

Documents are generated in chunks of ``max_chars`` (800 for the published
checkpoints). Chunking is applied to the skeleton, and the outputs are joined,
so a 1500-character evaluation document becomes two chunks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from codec import config, skeletonize


class NativeTokenizer:
    """Adapter for the Hugging Face tokenizer with the interface we need."""

    def __init__(self, name: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.name = name

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    @property
    def pad_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def eos_id(self) -> int:
        return self.tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split into windows whose concatenation is exactly ``text``.

    Cuts happen at a space when possible, so a chunk boundary rarely falls in
    the middle of a word.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start:
                end = space + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _pair(tokenizer: NativeTokenizer, source: list[str], target: list[str]) -> dict:
    return {
        "input_ids": tokenizer.encode(" ".join(source)),
        # The end-of-sequence token is what teaches the decoder to stop; without
        # it generation runs to max_new_tokens and the output rambles.
        "labels": tokenizer.encode(" ".join(target)) + [tokenizer.eos_id],
    }


def build_pairs(
    texts: list[str],
    tokenizer: NativeTokenizer,
    *,
    max_chars: int = config.TRAIN_MAX_CHARS,
) -> list[dict]:
    """Source/target pairs for seq2seq training.

    Chunks are built from aligned word sequences: the skeleton keeps every
    space, so skeleton and working text have the same number of space-separated
    tokens. Chunking both strings by the same word boundary keeps them in sync;
    chunking them independently does not.
    """
    pairs: list[dict] = []

    for text in texts:
        if not text.strip():
            continue
        prepared = skeletonize.prepare(text)
        source_words = prepared.skeleton.text.split(" ")
        target_words = prepared.working.split(" ")
        if len(source_words) != len(target_words):
            raise ValueError("skeleton and working text lost word alignment")

        source_chunk: list[str] = []
        target_chunk: list[str] = []
        size = 0

        for source_word, target_word in zip(source_words, target_words):
            if source_chunk and size + len(source_word) + 1 > max_chars:
                pairs.append(_pair(tokenizer, source_chunk, target_chunk))
                source_chunk, target_chunk, size = [], [], 0
            source_chunk.append(source_word)
            target_chunk.append(target_word)
            size += len(source_word) + 1

        if source_chunk:
            pairs.append(_pair(tokenizer, source_chunk, target_chunk))

    return pairs


class T5Restorer:
    """Decoder that restores a working text from a skeleton."""

    def __init__(
        self,
        model,
        tokenizer: NativeTokenizer,
        *,
        name: str = "t5",
        max_chars: int = config.TRAIN_MAX_CHARS,
        batch_size: int = 8,
        max_new_tokens: int = 512,
        num_beams: int = 1,
        no_repeat_ngram_size: int = 0,
        length_penalty: float = 1.0,
        early_stopping: bool = False,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        self.max_chars = max_chars
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.device = device or ("cuda" if _has_cuda() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def decode(self, prepared: skeletonize.Prepared, reference: str | None = None) -> str:
        import torch

        chunks = chunk_text(prepared.skeleton.text, self.max_chars)
        outputs: list[str] = []

        with torch.no_grad():
            for start in range(0, len(chunks), self.batch_size):
                batch = chunks[start : start + self.batch_size]
                encoded = [self.tokenizer.encode(chunk) for chunk in batch]
                width = max(len(ids) for ids in encoded)
                # Do not let a chunk run to the global cap: a restored text is
                # at most ~2.5x longer than its skeleton.
                budget = min(self.max_new_tokens, int(2.5 * width) + 16)
                input_ids = torch.tensor(
                    [
                        ids + [self.tokenizer.pad_id] * (width - len(ids))
                        for ids in encoded
                    ],
                    device=self.device,
                )
                attention = torch.tensor(
                    [[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded],
                    device=self.device,
                )
                generated = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention,
                    max_new_tokens=budget,
                    num_beams=self.num_beams,
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    length_penalty=self.length_penalty,
                    early_stopping=self.early_stopping,
                    do_sample=False,
                    eos_token_id=self.tokenizer.eos_id,
                    pad_token_id=self.tokenizer.pad_id,
                )
                outputs.extend(
                    self.tokenizer.decode(row.tolist()) for row in generated
                )

        return "".join(outputs)


def _has_cuda() -> bool:
    import torch

    return torch.cuda.is_available()


def checkpoint_meta(model_dir: Path) -> dict:
    path = Path(model_dir) / "meta.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_restorer(
    model_dir,
    *,
    name: str | None = None,
    device: str | None = None,
    **decoding,
) -> T5Restorer:
    """Load a fine-tuned adapter or a full model from ``model_dir``."""
    from transformers import AutoModelForSeq2SeqLM

    model_dir = Path(model_dir)
    meta = checkpoint_meta(model_dir)
    base_name = meta.get("checkpoint") or config.MODELS[meta.get("model", "rut5_base")]

    if meta.get("lora", True):
        base = AutoModelForSeq2SeqLM.from_pretrained(base_name)
        base.config.decoder_start_token_id = meta.get("pad_id", 0)
        from peft import PeftModel

        base = PeftModel.from_pretrained(base, str(model_dir))
    else:
        base = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
        base.config.decoder_start_token_id = meta.get("pad_id", 0)

    return T5Restorer(
        base,
        NativeTokenizer(base_name),
        name=name or model_dir.name,
        max_chars=meta.get("max_chars", config.TRAIN_MAX_CHARS),
        device=device,
        **decoding,
    )
