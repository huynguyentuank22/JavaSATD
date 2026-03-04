# faithfulness_eval.py
# ----------------------------------------------------------------
# Faithfulness evaluation (Deletion / Sufficiency) for IG
# explanations, with Random-k and Bottom-k baselines.
#
# How to run on Kaggle:
#   1. Run train_gridsearch.py + explain_ig.py first.
#   2. Set CONFIG["MODEL_NAME"] to the model under evaluation.
#   3. !python faithfulness_eval.py
#
# Standalone: python faithfulness_eval.py
# ----------------------------------------------------------------

import os, sys, json, random, warnings
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config_shared import (
    set_seed, get_device, ensure_dirs, load_dataframe,
    get_mask_token_id,
)

warnings.filterwarnings("ignore")

from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════
CONFIG = {
    # ── Paths ───────────────────────────────────────────────────
    "OUTPUT_ROOT"   : "/kaggle/working/",

    # ── Which model ─────────────────────────────────────────────
    "MODEL_NAME"    : "bert-base-uncased",  # change as needed

    # ── Faithfulness settings ────────────────────────────────────
    "FAITHFULNESS_K": [5, 10, 20],
    "FAITHFULNESS_N": None,  # None = all; int = random subset
    "BATCH_SIZE"    : 32,

    # ── Misc ────────────────────────────────────────────────────
    "SEED"          : 42,
    "NUM_WORKERS"   : 0,
}
# ════════════════════════════════════════════════════════════════


# ────────────────────────────────────────────────────────────────
# Masking helpers
# ────────────────────────────────────────────────────────────────
def mask_words(input_ids: list, attention_mask: list, tti: list,
               word_to_positions: dict, word_ids_to_mask: list,
               mask_id: int) -> tuple:
    """
    Return new (input_ids, attention_mask, tti) with the specified
    word positions replaced by mask_id.
    word_to_positions: dict[str(word_id) -> [pos1, pos2, ...]]
    word_ids_to_mask : list of word_id keys (strings)
    """
    ids = input_ids.copy()
    for wid in word_ids_to_mask:
        for pos in word_to_positions.get(str(wid), []):
            if pos < len(ids):
                ids[pos] = mask_id
    return ids, attention_mask, tti


def keep_only_words(input_ids: list, attention_mask: list, tti: list,
                    word_to_positions: dict, word_ids_to_keep: list,
                    mask_id: int, all_valid_word_ids: list) -> tuple:
    """
    Keep top-k words, mask ALL other valid word positions.
    """
    keep_set = set(str(w) for w in word_ids_to_keep)
    to_mask  = [w for w in all_valid_word_ids if str(w) not in keep_set]
    return mask_words(input_ids, attention_mask, tti,
                      word_to_positions, to_mask, mask_id)


# ────────────────────────────────────────────────────────────────
# Batch inference helper
# ────────────────────────────────────────────────────────────────
@torch.no_grad()
def batch_predict_probs(model, batch_input_ids, batch_attn, batch_tti,
                        device) -> np.ndarray:
    """
    batch_input_ids : list of lists (variable-length already padded to max_len)
    Returns ndarray [B, num_classes]
    """
    ids_t  = torch.tensor(batch_input_ids, dtype=torch.long).to(device)
    attn_t = torch.tensor(batch_attn,      dtype=torch.long).to(device)
    tti_t  = (torch.tensor(batch_tti, dtype=torch.long).to(device)
              if batch_tti[0] is not None else None)

    out    = model(input_ids=ids_t, attention_mask=attn_t,
                   token_type_ids=tti_t)
    probs  = torch.softmax(out.logits, dim=-1).cpu().numpy()
    return probs


# ────────────────────────────────────────────────────────────────
# Selection strategies
# ────────────────────────────────────────────────────────────────
def select_top_k(word_scores_dict: dict, k: int) -> list:
    """Return k word_id keys with HIGHEST score."""
    sorted_words = sorted(word_scores_dict.items(),
                          key=lambda x: float(x[1]), reverse=True)
    return [wid for wid, _ in sorted_words[:k]]


def select_bottom_k(word_scores_dict: dict, k: int) -> list:
    """Return k word_id keys with LOWEST score."""
    sorted_words = sorted(word_scores_dict.items(),
                          key=lambda x: float(x[1]), reverse=False)
    return [wid for wid, _ in sorted_words[:k]]


def select_random_k(all_valid_word_ids: list, k: int, rng) -> list:
    """Return k word_ids chosen uniformly at random (no replacement)."""
    pool = list(all_valid_word_ids)
    if k >= len(pool):
        return pool
    return rng.sample(pool, k)


# ────────────────────────────────────────────────────────────────
# Evaluate faithfulness for one sample (all k values, all methods)
# ────────────────────────────────────────────────────────────────
def evaluate_sample(row, model, device, mask_id, k_list, rng):
    """
    row : pandas Series from explanations.parquet

    Returns list of dicts, one per (method, k).
    """
    input_ids       = json.loads(row["input_ids"])
    attention_mask  = json.loads(row["attention_mask"])
    tti_raw         = json.loads(row["token_type_ids"])
    tti             = tti_raw  # may be None or list

    # word_scores_dict: {str(word_id): float}
    word_scores_dict = json.loads(row["word_scores"])
    word_to_pos      = json.loads(row["word_to_positions"])

    pred_class   = int(row["pred_class_id"])
    p_orig       = float(row["p_orig"])
    n_valid      = len(word_scores_dict)
    all_valid    = list(word_scores_dict.keys())   # str keys

    results = []

    for k in k_list:
        k_eff = min(k, n_valid)

        # ── IG (top-k) ──────────────────────────────────────────
        ig_top   = select_top_k(word_scores_dict, k_eff)
        # ── Bottom-k ────────────────────────────────────────────
        bot_top  = select_bottom_k(word_scores_dict, k_eff)
        # ── Random-k ─────────────────────────────────────────────
        rand_top = select_random_k(all_valid, k_eff, rng)

        methods = [
            ("IG",     ig_top),
            ("Bottom", bot_top),
            ("Random", rand_top),
        ]

        for method_name, selected_words in methods:
            # ── Deletion: mask top-k selected ───────────────────
            del_ids, del_attn, del_tti = mask_words(
                input_ids, attention_mask, tti,
                word_to_pos, selected_words, mask_id)

            # ── Sufficiency: keep only top-k selected ───────────
            suf_ids, suf_attn, suf_tti = keep_only_words(
                input_ids, attention_mask, tti,
                word_to_pos, selected_words, mask_id, all_valid)

            # ── Batch predict (del + suf at once) ───────────────
            batch_ids  = [del_ids,  suf_ids]
            batch_attn_= [del_attn, suf_attn]
            batch_tti_ = [del_tti,  suf_tti]

            probs = batch_predict_probs(
                model,
                batch_ids,
                batch_attn_,
                batch_tti_,
                device,
            )
            p_del = float(probs[0, pred_class])
            p_suf = float(probs[1, pred_class])

            delta_del = p_orig - p_del
            delta_suf = p_orig - p_suf

            results.append({
                "id"        : row["id"],
                "true_label": row["true_label"],
                "pred_label": row["pred_label"],
                "method"    : method_name,
                "k"         : k,
                "k_eff"     : k_eff,
                "p_orig"    : p_orig,
                "p_del"     : p_del,
                "p_suf"     : p_suf,
                "delta_del" : delta_del,
                "delta_suf" : delta_suf,
            })

    return results


# ────────────────────────────────────────────────────────────────
# Summary helpers
# ────────────────────────────────────────────────────────────────
def build_overall_summary(raw_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Mean/std of delta_del and delta_suf per (method, k)."""
    grp = raw_df.groupby(["method", "k"]).agg(
        delta_del_mean=("delta_del", "mean"),
        delta_del_std =("delta_del", "std"),
        delta_suf_mean=("delta_suf", "mean"),
        delta_suf_std =("delta_suf", "std"),
        n_samples     =("id",        "count"),
    ).reset_index()
    grp.insert(0, "model_name", model_name)
    return grp


def build_perclass_summary(raw_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Mean/std per (pred_label, method, k)."""
    grp = raw_df.groupby(["pred_label", "method", "k"]).agg(
        delta_del_mean=("delta_del", "mean"),
        delta_del_std =("delta_del", "std"),
        delta_suf_mean=("delta_suf", "mean"),
        delta_suf_std =("delta_suf", "std"),
        n_samples     =("id",        "count"),
    ).reset_index()
    grp.insert(0, "model_name", model_name)
    return grp


def print_comparison(overall_df: pd.DataFrame):
    """Print a quick comparison table for all k values."""
    print("\n── Faithfulness summary (delta_del ↑ better for IG, "
          "delta_suf ↓ better for IG) ──")
    print(overall_df.to_string(index=False))


# ────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────
def main():
    cfg        = CONFIG
    seed       = cfg["SEED"]
    set_seed(seed)
    rng        = random.Random(seed)    # separate RNG for random-k selection
    device     = get_device()
    model_name = cfg["MODEL_NAME"]
    model_slug = model_name.replace("/", "_")
    out_dir    = Path(cfg["OUTPUT_ROOT"]) / model_slug
    ensure_dirs(out_dir)

    print(f"Device : {device}")
    print(f"Model  : {model_name}")

    # ── Load explanations ────────────────────────────────────────
    expl_path = out_dir / "explanations.parquet"
    if not expl_path.exists():
        raise FileNotFoundError(
            f"{expl_path} not found. Run explain_ig.py first."
        )
    expl_df = pd.read_parquet(str(expl_path))
    print(f"Loaded {len(expl_df)} explanations from {expl_path}")

    if (cfg["FAITHFULNESS_N"] is not None
            and cfg["FAITHFULNESS_N"] < len(expl_df)):
        expl_df = expl_df.sample(
            n=cfg["FAITHFULNESS_N"], random_state=seed).reset_index(drop=True)
        print(f"Using FAITHFULNESS_N={cfg['FAITHFULNESS_N']} subset")

    # ── Load model ───────────────────────────────────────────────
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

    mask_id = get_mask_token_id(tokenizer)
    print(f"Mask token id: {mask_id}")

    # ── Run faithfulness evaluation ──────────────────────────────
    all_results = []

    for _, row in tqdm(expl_df.iterrows(), total=len(expl_df),
                       desc="Faithfulness eval"):
        try:
            res = evaluate_sample(
                row, model, device, mask_id,
                cfg["FAITHFULNESS_K"], rng,
            )
            for r in res:
                r["model_name"] = model_name
            all_results.extend(res)
        except Exception as e:
            print(f"  [WARN] sample {row['id']} failed: {e}")

    raw_df = pd.DataFrame(all_results)

    # ── Save raw results ─────────────────────────────────────────
    raw_path = out_dir / "faithfulness_raw.parquet"
    raw_df.to_parquet(str(raw_path), index=False)
    print(f"\nRaw faithfulness results → {raw_path}")

    # ── Build & save summaries ───────────────────────────────────
    overall_df  = build_overall_summary(raw_df, model_name)
    perclass_df = build_perclass_summary(raw_df, model_name)

    overall_path  = out_dir / "faithfulness_summary_overall.csv"
    perclass_path = out_dir / "faithfulness_summary_perclass.csv"
    overall_df.to_csv(str(overall_path),  index=False)
    perclass_df.to_csv(str(perclass_path), index=False)
    print(f"Overall summary  → {overall_path}")
    print(f"Per-class summary→ {perclass_path}")

    # ── Print comparison ─────────────────────────────────────────
    print_comparison(overall_df)

    # ── Quick sanity check: is IG better than Random/Bottom? ─────
    print("\n── Sanity check (IG vs baselines) ──")
    for k in cfg["FAITHFULNESS_K"]:
        sub = overall_df[overall_df["k"] == k].set_index("method")
        methods = ["IG", "Random", "Bottom"]
        present = [m for m in methods if m in sub.index]
        if len(present) < 2:
            continue
        print(f"\n  k={k}:")
        for m in present:
            ddm = sub.loc[m, "delta_del_mean"]
            dsm = sub.loc[m, "delta_suf_mean"]
            print(f"    {m:8s}: delta_del={ddm:+.4f}  delta_suf={dsm:+.4f}")
        if "IG" in sub.index and "Random" in sub.index:
            ig_dd    = sub.loc["IG",     "delta_del_mean"]
            rand_dd  = sub.loc["Random", "delta_del_mean"]
            bot_dd   = sub.loc["Bottom", "delta_del_mean"] if "Bottom" in sub.index else None
            ig_suf   = sub.loc["IG",     "delta_suf_mean"]
            rand_suf = sub.loc["Random", "delta_suf_mean"]
            bot_suf  = sub.loc["Bottom", "delta_suf_mean"] if "Bottom" in sub.index else None
            ok_del_rand = ig_dd > rand_dd
            ok_del_bot  = (bot_dd is None) or (ig_dd > bot_dd)
            ok_suf_rand = ig_suf < rand_suf
            ok_suf_bot  = (bot_suf is None) or (ig_suf < bot_suf)
            print(f"    IG del>Random: {ok_del_rand}  IG del>Bottom: {ok_del_bot}")
            print(f"    IG suf<Random: {ok_suf_rand}  IG suf<Bottom: {ok_suf_bot}")

    print("\n[faithfulness_eval.py] DONE.")


if __name__ == "__main__":
    main()
