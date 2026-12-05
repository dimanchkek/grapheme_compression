"""Paths and constants shared by the codec, the models and the evaluation.

Only L1 is implemented here: vowels are deleted, case, punctuation and spaces
are kept. That is the mode described in the paper; the other policies from the
parent study are out of scope.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "taiga_corpus"
CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "eval" / "results"
FITTED_DIR = RESULTS_DIR / "fitted"
FIGURES_DIR = RESULTS_DIR / "figures"
NOTEBOOKS_DIR = ROOT / "notebooks"

# --- Reproducibility -------------------------------------------------------

SEED = 42

# --- Codec -----------------------------------------------------------------

#: Cyrillic vowels removed by the policy. `й`, `ь`, `ъ` are not vowels.
VOWELS = frozenset("аеёиоуыэюя")

#: zstd level used for the container body.
ZSTD_LEVEL = 22

# --- Data ------------------------------------------------------------------

GENRES = ("news", "fiction", "conversation", "social", "popular_science")

GENRE_LABELS = {
    "news": "новости",
    "fiction": "худ. литература",
    "conversation": "разговорная",
    "social": "соцсети",
    "popular_science": "научпоп",
}

#: Evaluation protocol from the paper: the first 1500 characters of a document.
EVAL_MAX_CHARS = 1500

#: Documents per genre on the test split; smaller genres contribute all of
#: theirs, which is why the protocol has 163 documents and not 250.
EVAL_LIMIT = 50

#: Training chunk length used by the published checkpoints.
TRAIN_MAX_CHARS = 800

# --- Models ----------------------------------------------------------------

MODELS = {
    "rut5_base": "cointegrated/rut5-base",
    "rut5_large": "ai-forever/ruT5-large",
}

#: LoRA targets: every attention projection plus both FFN matrices, in the
#: encoder, the decoder and the decoder's cross-attention.
LORA_TARGETS = ("q", "k", "v", "o", "wi", "wo")
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_LR = 3e-4
FULL_LR = 5e-5

#: Parameters of the two published checkpoints, for the cost table. The full
#: number is the model as loaded by transformers (the LM head is not tied to
#: the embeddings in this checkpoint), which is also what PEFT reports.
BASE_PARAMS = 253_549_824
LORA_PARAMS = 9_240_576
