# config_shared.py
# ----------------------------------------------------------------
# Shared utilities for the Technical-Debt classification pipeline.
# How to use on Kaggle:
#   1. Upload this file alongside the other pipeline files.
#   2. Each pipeline file imports helpers from here.
#   3. Do NOT run this file directly – it is a library module.
# ----------------------------------------------------------------

import os
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path


# ────────────────────────────────────────────────────────────────
# Reproducibility
# ────────────────────────────────────────────────────────────────
def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ────────────────────────────────────────────────────────────────
# Device
# ────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    """Return GPU if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ────────────────────────────────────────────────────────────────
# Directory helpers
# ────────────────────────────────────────────────────────────────
def ensure_dirs(*paths) -> None:
    """Create directories (mkdir -p) for each path given."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


# ────────────────────────────────────────────────────────────────
# Data loading
# ────────────────────────────────────────────────────────────────
def load_dataframe(path: str) -> pd.DataFrame:
    """
    Load CSV or Parquet file.
    Detects format from file extension.
    """
    path = str(path)
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    print(f"[load_dataframe] Loaded {len(df):,} rows from {path}")
    return df


# ────────────────────────────────────────────────────────────────
# Label encoding helpers
# ────────────────────────────────────────────────────────────────
def build_label_maps(labels):
    """
    Given an iterable of string labels, return:
      label2id : dict[str -> int]   (sorted alphabetically for reproducibility)
      id2label : dict[int -> str]
    """
    unique = sorted(set(labels))
    label2id = {lbl: idx for idx, lbl in enumerate(unique)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}
    return label2id, id2label


def encode_labels(series: pd.Series, label2id: dict) -> np.ndarray:
    """Map a pandas Series of string labels to integer numpy array."""
    return series.map(label2id).values.astype(np.int64)


# ────────────────────────────────────────────────────────────────
# Class-weight helper (for weighted cross-entropy)
# ────────────────────────────────────────────────────────────────
def compute_class_weights(y_train: np.ndarray, num_classes: int,
                          eps: float = 1e-6) -> torch.Tensor:
    """
    Inverse-frequency weighting on the training split.
    weight[c] = N_total / (N_c + eps)
    Returned as a float32 torch.Tensor of shape (num_classes,).
    """
    n_total = len(y_train)
    weights = []
    for c in range(num_classes):
        n_c = np.sum(y_train == c)
        weights.append(n_total / (n_c + eps))
    w = torch.tensor(weights, dtype=torch.float32)
    print(f"[compute_class_weights] weights: {w.tolist()}")
    return w


# ────────────────────────────────────────────────────────────────
# Tokenizer type detector
# ────────────────────────────────────────────────────────────────
def get_tokenizer_type(model_name: str) -> str:
    """
    Return 'wordpiece' for BERT-style models,
           'bpe'       for RoBERTa/DeBERTa-style models.
    Used downstream for subword→word merge logic.
    """
    name_lower = model_name.lower()
    if "roberta" in name_lower or "deberta" in name_lower:
        return "bpe"
    return "wordpiece"


# ────────────────────────────────────────────────────────────────
# Subword → word token alignment
# ────────────────────────────────────────────────────────────────
def subword_to_word_mapping(tokens: list, tokenizer_type: str) -> list:
    """
    Compute a list of word indices, one per token.
    Returns word_ids: list[int | None]
      None  => special token (no corresponding word)
    
    WordPiece (BERT):  token starting with "##" → same word as previous.
    BPE (RoBERTa/DeBERTa): token starting with "Ġ" → new word;
                            first non-special token is also a new word.
    """
    word_ids = []
    current_word = -1

    if tokenizer_type == "wordpiece":
        for tok in tokens:
            if tok in ("[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"):
                word_ids.append(None)
            elif tok.startswith("##"):
                # continuation of previous word
                word_ids.append(current_word)
            else:
                current_word += 1
                word_ids.append(current_word)
    else:  # bpe
        in_seq = False
        for tok in tokens:
            if tok in ("<s>", "</s>", "<pad>", "<unk>", "<mask>",
                       "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"):
                word_ids.append(None)
                in_seq = False
            elif tok.startswith("Ġ") or not in_seq:
                current_word += 1
                word_ids.append(current_word)
                in_seq = True
            else:
                word_ids.append(current_word)

    return word_ids


# ────────────────────────────────────────────────────────────────
# Aggregate token scores → word scores
# ────────────────────────────────────────────────────────────────
def aggregate_token_to_word(token_scores: np.ndarray,
                             word_ids: list) -> dict:
    """
    Sum token attributions that share the same word_id.
    Returns: dict[word_id -> float]  (word_ids == None are skipped)
    """
    word_scores = {}
    for score, wid in zip(token_scores, word_ids):
        if wid is None:
            continue
        word_scores[wid] = word_scores.get(wid, 0.0) + float(score)
    return word_scores


# ────────────────────────────────────────────────────────────────
# Token → word text reconstruction
# ────────────────────────────────────────────────────────────────
def tokens_to_words(tokens: list, tokenizer_type: str) -> dict:
    """
    Build dict[word_id -> word_text] from a token list.
    Strips ## and Ġ prefixes.
    """
    word_texts = {}
    word_id = -1
    in_seq = False

    if tokenizer_type == "wordpiece":
        for tok in tokens:
            if tok in ("[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"):
                pass
            elif tok.startswith("##"):
                word_texts[word_id] = word_texts.get(word_id, "") + tok[2:]
            else:
                word_id += 1
                word_texts[word_id] = tok
    else:
        for tok in tokens:
            if tok in ("<s>", "</s>", "<pad>", "<unk>", "<mask>",
                       "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"):
                in_seq = False
            elif tok.startswith("Ġ") or not in_seq:
                word_id += 1
                word_texts[word_id] = tok.lstrip("Ġ")
                in_seq = True
            else:
                word_texts[word_id] = word_texts.get(word_id, "") + tok

    return word_texts


# ────────────────────────────────────────────────────────────────
# Mask token id helper
# ────────────────────────────────────────────────────────────────
def get_mask_token_id(tokenizer) -> int:
    """Return mask_token_id if available, else pad_token_id."""
    if tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    return tokenizer.pad_token_id


if __name__ == "__main__":
    print("config_shared.py is a utility module. Import it; do not run it directly.")
