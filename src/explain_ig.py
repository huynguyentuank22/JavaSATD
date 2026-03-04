# explain_ig.py
# ----------------------------------------------------------------
# Integrated Gradients (IG) explanations for Technical-Debt
# classification models.
#
# How to run on Kaggle:
#   1. Ensure train_gridsearch.py has already produced checkpoints.
#   2. Set CONFIG["MODEL_NAME"] to the model you want to explain.
#   3. !python explain_ig.py
#
# Standalone: python explain_ig.py
# ----------------------------------------------------------------

import os, sys, json, warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

# ── Allow importing config_shared from same directory ──────────
sys.path.insert(0, str(Path(__file__).parent))
from config_shared import (
    set_seed, get_device, ensure_dirs, load_dataframe,
    build_label_maps, encode_labels,
    get_tokenizer_type, subword_to_word_mapping,
    aggregate_token_to_word, tokens_to_words,
)

warnings.filterwarnings("ignore")

# Captum import guard
try:
    from captum.attr import IntegratedGradients
except ImportError as e:
    raise ImportError(
        "captum is required: pip install captum"
    ) from e

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════
CONFIG = {
    # ── Paths ───────────────────────────────────────────────────
    "DATA_PATH"    : "/kaggle/input/datasets/mclannguyn/java-comment/technical_debt_preprocessed.parquet",
    "TEXT_COL"     : "cleaned_text",
    "LABEL_COL"    : "classification",
    "OUTPUT_ROOT"  : "outputs",

    # ── Which model to explain ───────────────────────────────────
    # Must match a subfolder under OUTPUT_ROOT produced by train_gridsearch.py
    "MODEL_NAME"   : "bert-base-uncased",  # change as needed

    # ── Explanation settings ─────────────────────────────────────
    "MAX_LENGTH"   : 256,
    "EXPLAIN_N"    : None,   # None = all test samples; int = random subset
    "EXPLAIN_BATCH": 1,      # IG is memory-heavy; keep at 1 for safety
    "TOP_K_LIST"   : [5, 10, 20],
    "IG_STEPS"     : 50,     # number of IG approximation steps

    # ── Misc ────────────────────────────────────────────────────
    "SEED"         : 42,
}
# ════════════════════════════════════════════════════════════════


# ────────────────────────────────────────────────────────────────
# Model wrapper for Captum (takes embeddings as input)
# ────────────────────────────────────────────────────────────────
class EmbeddingForwardWrapper(torch.nn.Module):
    """
    Wraps a HuggingFace sequence-classification model so that
    Captum can differentiate through the input embeddings.

    forward(inputs_embeds, attention_mask, token_type_ids?)
      -> log-softmax output  (shape: [B, num_labels])
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs_embeds, attention_mask, token_type_ids=None):
        kwargs = dict(inputs_embeds=inputs_embeds,
                      attention_mask=attention_mask)
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.model(**kwargs)
        return torch.log_softmax(out.logits, dim=-1)


# ────────────────────────────────────────────────────────────────
# Helper: get the embedding layer from a HF model
# ────────────────────────────────────────────────────────────────
def get_word_embeddings(model, model_name: str):
    """
    Return the word embedding module so we can call .weight directly.
    Works for BERT, RoBERTa, DeBERTa.
    """
    base = model.base_model  # e.g. model.bert / model.roberta / model.deberta
    # Try common attribute patterns
    for attr in ("embeddings", "embeddings_project"):
        emb_module = getattr(base, attr, None)
        if emb_module is not None:
            word_emb = getattr(emb_module, "word_embeddings", None)
            if word_emb is not None:
                return word_emb
    raise AttributeError(
        f"Cannot find word_embeddings in model {model_name}. "
        "Add a manual case in get_word_embeddings()."
    )


# ────────────────────────────────────────────────────────────────
# Single-sample IG explanation
# ────────────────────────────────────────────────────────────────
@torch.no_grad()
def get_embeddings(model, input_ids, token_type_ids, model_name):
    """Convert input_ids -> embedding tensor (detached from graph)."""
    word_emb = get_word_embeddings(model, model_name)
    embeds   = word_emb(input_ids)          # [1, L, H]
    return embeds


def run_ig_one_sample(wrapper, emb, attention_mask, token_type_ids,
                      target_class, ig_steps, device):
    """
    Run Integrated Gradients for one sample.

    Returns:
        attrs: np.ndarray of shape (L,)  – per-token attribution scores
               (abs sum over hidden dim)
    """
    ig = IntegratedGradients(wrapper)

    baseline = torch.zeros_like(emb)

    kwargs = {"attention_mask": attention_mask}
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids

    attributions, _ = ig.attribute(
        emb,
        baselines=baseline,
        target=target_class,
        additional_forward_args=(attention_mask,
                                 token_type_ids if token_type_ids is not None
                                 else None),
        n_steps=ig_steps,
        return_convergence_delta=True,
        internal_batch_size=1,
    )
    # attributions: [1, L, H]  ->  [L]  (abs sum over H)
    token_scores = attributions.squeeze(0).sum(-1).abs().detach().cpu().numpy()
    return token_scores


# ────────────────────────────────────────────────────────────────
# Build explanation for one sample
# ────────────────────────────────────────────────────────────────
def explain_sample(text, model, wrapper, tokenizer, tokenizer_type,
                   max_length, ig_steps, top_k_list, device, model_name):
    """
    Returns a dict with prediction info and word-level attributions.
    """
    enc = tokenizer(
        text,
        max_length=max_length, truncation=True,
        padding="max_length", return_tensors="pt",
    )
    input_ids      = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    tti = enc.get("token_type_ids")
    if tti is not None:
        tti = tti.to(device)

    # ── Predict ─────────────────────────────────────────────────
    with torch.no_grad():
        emb = get_embeddings(model, input_ids, tti, model_name)
        emb = emb.detach().requires_grad_(True)
        kwg = {"inputs_embeds": emb, "attention_mask": attention_mask}
        if tti is not None:
            kwg["token_type_ids"] = tti
        logits = model(**kwg).logits
        probs  = torch.softmax(logits, dim=-1).squeeze(0)
        pred_class = int(probs.argmax().item())
        p_orig     = float(probs[pred_class].item())

    # ── IG attributions ─────────────────────────────────────────
    emb_ig = emb.detach().requires_grad_(True)
    ig_kw  = dict(
        attention_mask=attention_mask,
    )
    if tti is not None:
        ig_kw["token_type_ids"] = tti

    ig     = IntegratedGradients(wrapper)
    attrs, _ = ig.attribute(
        emb_ig,
        baselines=torch.zeros_like(emb_ig),
        target=pred_class,
        additional_forward_args=(attention_mask,
                                 tti if tti is not None else None),
        n_steps=ig_steps,
        return_convergence_delta=True,
        internal_batch_size=1,
    )
    token_scores = attrs.squeeze(0).sum(-1).abs().detach().cpu().numpy()

    # ── Subword → word ───────────────────────────────────────────
    tokens    = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())
    seq_len   = int(attention_mask.squeeze(0).sum().item())
    tokens    = tokens[:seq_len]
    token_scores = token_scores[:seq_len]

    word_ids  = subword_to_word_mapping(tokens, tokenizer_type)
    word_scores_dict = aggregate_token_to_word(token_scores, word_ids)
    word_texts_dict  = tokens_to_words(tokens, tokenizer_type)

    # Filter special tokens (None word_ids already excluded by aggregate fn)
    special_ids = set(tokenizer.all_special_ids)

    # Build sorted word list
    words_sorted = sorted(word_scores_dict.items(),
                          key=lambda x: x[1], reverse=True)

    top_words = {}
    for k in top_k_list:
        top_words[f"top_{k}"] = [
            (word_texts_dict.get(wid, ""), score)
            for wid, score in words_sorted[:k]
        ]

    return {
        "pred_class"      : pred_class,
        "p_orig"          : p_orig,
        "probs_all"       : probs.detach().cpu().numpy().tolist(),
        "word_scores"     : {word_texts_dict.get(wid, f"w{wid}"): sc
                              for wid, sc in word_scores_dict.items()},
        "top_words"       : top_words,
        "n_valid_words"   : len(word_scores_dict),
        # Keep subword-level positions for faithfulness masking
        "word_to_positions": _build_word_to_positions(word_ids),
        "input_ids_list"  : input_ids.squeeze(0).tolist(),
        "attention_mask_list": attention_mask.squeeze(0).tolist(),
        "tti_list"        : tti.squeeze(0).tolist() if tti is not None else None,
        "word_scores_dict": {str(k): v for k, v in word_scores_dict.items()},
    }


def _build_word_to_positions(word_ids: list) -> dict:
    """Map word_id -> list of token positions within the sequence."""
    mapping = {}
    for pos, wid in enumerate(word_ids):
        if wid is None:
            continue
        mapping.setdefault(str(wid), []).append(pos)
    return mapping


# ────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────
def main():
    cfg        = CONFIG
    seed       = cfg["SEED"]
    set_seed(seed)
    device     = get_device()
    model_name = cfg["MODEL_NAME"]
    model_slug = model_name.replace("/", "_")
    out_dir    = Path(cfg["OUTPUT_ROOT"]) / model_slug
    ensure_dirs(out_dir)

    print(f"Device : {device}")
    print(f"Model  : {model_name}")

    # ── Load split info ─────────────────────────────────────────
    split_path = Path(cfg["OUTPUT_ROOT"]) / "split_info.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"split_info.json not found at {split_path}. "
            "Run train_gridsearch.py first."
        )
    with open(split_path) as f:
        split_info = json.load(f)
    id2label = {int(k): v for k, v in split_info["id2label"].items()}
    label2id = split_info["label2id"]
    idx_test = split_info["idx_test"]

    # ── Load data ───────────────────────────────────────────────
    df = load_dataframe(cfg["DATA_PATH"])
    df = df.dropna(subset=[cfg["TEXT_COL"], cfg["LABEL_COL"]])
    df[cfg["TEXT_COL"]] = df[cfg["TEXT_COL"]].astype(str)
    df_test = df.iloc[idx_test].reset_index(drop=True)
    print(f"Test samples: {len(df_test)}")

    # Optional subset
    if cfg["EXPLAIN_N"] is not None and cfg["EXPLAIN_N"] < len(df_test):
        df_test = df_test.sample(
            n=cfg["EXPLAIN_N"], random_state=seed).reset_index(drop=True)
        print(f"Using EXPLAIN_N={cfg['EXPLAIN_N']} subset")

    # ── Load best checkpoint ─────────────────────────────────────
    grid_summary_path = out_dir / "grid_summary.json"
    if not grid_summary_path.exists():
        raise FileNotFoundError(
            f"{grid_summary_path} not found. Run train_gridsearch.py first."
        )
    with open(grid_summary_path) as f:
        grid_summary = json.load(f)
    best_lr_tag = grid_summary["best_lr_tag"]
    ckpt_path   = out_dir / best_lr_tag / "checkpoint_best"
    print(f"Loading checkpoint: {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_path)
    ).to(device)
    model.eval()

    wrapper      = EmbeddingForwardWrapper(model).to(device)
    tok_type     = get_tokenizer_type(model_name)

    # ── Run explanations ─────────────────────────────────────────
    records = []
    texts   = df_test[cfg["TEXT_COL"]].tolist()
    true_labels = df_test[cfg["LABEL_COL"]].tolist()

    for i, (text, true_lbl) in enumerate(
            tqdm(zip(texts, true_labels), total=len(texts),
                 desc="IG explanations")):
        try:
            exp = explain_sample(
                text, model, wrapper, tokenizer, tok_type,
                cfg["MAX_LENGTH"], cfg["IG_STEPS"], cfg["TOP_K_LIST"],
                device, model_name,
            )
        except Exception as e:
            print(f"  [WARN] sample {i} failed: {e}")
            continue

        rec = {
            "id"             : i,
            "true_label"     : true_lbl,
            "pred_label"     : id2label[exp["pred_class"]],
            "pred_class_id"  : exp["pred_class"],
            "p_orig"         : exp["p_orig"],
            "n_valid_words"  : exp["n_valid_words"],
            "input_ids"      : json.dumps(exp["input_ids_list"]),
            "attention_mask" : json.dumps(exp["attention_mask_list"]),
            "token_type_ids" : json.dumps(exp["tti_list"]),
            "word_scores"    : json.dumps(exp["word_scores_dict"]),
            "word_to_positions": json.dumps(exp["word_to_positions"]),
        }
        # Add top-k words for each k
        for k in cfg["TOP_K_LIST"]:
            rec[f"top_{k}_words"] = json.dumps(exp["top_words"][f"top_{k}"])

        records.append(rec)

    expl_df = pd.DataFrame(records)
    out_path = out_dir / "explanations.parquet"
    expl_df.to_parquet(str(out_path), index=False)
    print(f"\nExplanations ({len(expl_df)}) → {out_path}")

    # Quick accuracy check
    correct = (expl_df["true_label"] == expl_df["pred_label"]).mean()
    print(f"Accuracy on explained subset: {correct:.4f}")

    print("\n[explain_ig.py] DONE.")


if __name__ == "__main__":
    main()
