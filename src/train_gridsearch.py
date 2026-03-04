# train_gridsearch.py
# ----------------------------------------------------------------
# Grid-search fine-tuning for Technical-Debt text classification.
#
# How to run on Kaggle:
#   1. Upload this file + config_shared.py + the preprocessed CSV.
#   2. In a Kaggle notebook cell:  !python train_gridsearch.py
#      Or run the file directly.
#   3. Outputs saved under CONFIG["OUTPUT_ROOT"].
#
# Standalone: python train_gridsearch.py
# ----------------------------------------------------------------

import os, sys, json, time, copy, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
from pathlib import Path

# ── Allow importing config_shared from same directory ──────────
sys.path.insert(0, str(Path(__file__).parent))
from config_shared import (
    set_seed, get_device, ensure_dirs, load_dataframe,
    build_label_maps, encode_labels, compute_class_weights,
)

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════
# CONFIG  –  edit these values to customise the run
# ════════════════════════════════════════════════════════════════
CONFIG = {
    # ── Data ────────────────────────────────────────────────────
    "DATA_PATH"     : "/kaggle/input/datasets/mclannguyn/java-comment/technical_debt_preprocessed.parquet",
    "TEXT_COL"      : "cleaned_text",
    "LABEL_COL"     : "classification",

    # ── Splits ──────────────────────────────────────────────────
    "TEST_SIZE"     : 0.1,
    "VAL_SIZE"      : 0.1,   # fraction of full dataset (not of train)
    "SEED"          : 42,

    # ── Model backbone(s) ───────────────────────────────────────
    # Set to a single-item list if you only want to train one model.
    "MODELS"        : [
        "bert-base-uncased",
        "roberta-base",
        "microsoft/deberta-base",
    ],

    # ── Hyper-parameters ────────────────────────────────────────
    "MAX_LENGTH"    : 256,
    "BATCH_SIZE"    : 16,
    "EPOCHS"        : 10,
    "LR_GRID"       : [1e-5, 2e-5, 3e-5],
    "WEIGHT_DECAY"  : 0.01,
    "WARMUP_RATIO"  : 0.1,

    # ── Early stopping ──────────────────────────────────────────
    "EARLY_STOPPING_PATIENCE": 3,

    # ── Class-weight eps ────────────────────────────────────────
    "CLASS_WEIGHT_EPS": 1e-6,

    # ── Output ──────────────────────────────────────────────────
    "OUTPUT_ROOT"   : "/kaggle/working/",

    # ── Misc ────────────────────────────────────────────────────
    "NUM_WORKERS"   : 0,   # set >0 only if running outside Kaggle Windows
    "FP16"          : True,  # mixed precision (needs GPU)
}
# ════════════════════════════════════════════════════════════════


# ────────────────────────────────────────────────────────────────
# Dataset
# ────────────────────────────────────────────────────────────────
class TDDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts      = list(texts)
        self.labels     = list(labels)
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids"     : enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            **( {"token_type_ids": enc["token_type_ids"].squeeze(0)}
                if "token_type_ids" in enc else {} ),
            "label"         : torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ────────────────────────────────────────────────────────────────
# Training / evaluation helpers
# ────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, scaler, use_fp16):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  Train", leave=False):
        optimizer.zero_grad()
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)
        tti = batch.get("token_type_ids")
        if tti is not None:
            tti = tti.to(device)

        with torch.cuda.amp.autocast(enabled=use_fp16):
            out    = model(input_ids=input_ids,
                           attention_mask=attention_mask,
                           token_type_ids=tti)
            logits = out.logits
            loss   = criterion(logits, labels)

        if use_fp16:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device, id2label):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(loader, desc="  Eval ", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)
        tti = batch.get("token_type_ids")
        if tti is not None:
            tti = tti.to(device)

        out    = model(input_ids=input_ids,
                       attention_mask=attention_mask,
                       token_type_ids=tti)
        logits = out.logits
        loss   = criterion(logits, labels)
        total_loss += loss.item()

        probs  = torch.softmax(logits, dim=-1)
        preds  = probs.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return (total_loss / len(loader), macro_f1,
            np.array(all_preds), np.array(all_labels), np.array(all_probs))


# ────────────────────────────────────────────────────────────────
# Grid-search for one model
# ────────────────────────────────────────────────────────────────
def run_gridsearch_for_model(model_name: str, cfg: dict,
                              train_texts, val_texts, test_texts,
                              train_labels, val_labels, test_labels,
                              class_weights, id2label):
    device  = get_device()
    use_fp16 = cfg["FP16"] and device.type == "cuda"

    model_slug = model_name.replace("/", "_")
    model_dir  = Path(cfg["OUTPUT_ROOT"]) / model_slug
    ensure_dirs(model_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = TDDataset(train_texts, train_labels, tokenizer, cfg["MAX_LENGTH"])
    val_ds   = TDDataset(val_texts,   val_labels,   tokenizer, cfg["MAX_LENGTH"])
    test_ds  = TDDataset(test_texts,  test_labels,  tokenizer, cfg["MAX_LENGTH"])

    train_loader = DataLoader(train_ds, batch_size=cfg["BATCH_SIZE"],
                              shuffle=True,  num_workers=cfg["NUM_WORKERS"])
    val_loader   = DataLoader(val_ds,   batch_size=cfg["BATCH_SIZE"]*2,
                              shuffle=False, num_workers=cfg["NUM_WORKERS"])
    test_loader  = DataLoader(test_ds,  batch_size=cfg["BATCH_SIZE"]*2,
                              shuffle=False, num_workers=cfg["NUM_WORKERS"])

    num_classes = len(id2label)
    crit_weights = class_weights.to(device)
    criterion    = nn.CrossEntropyLoss(weight=crit_weights)

    grid_results = []

    for lr in cfg["LR_GRID"]:
        print(f"\n[{model_name}] LR = {lr}")
        lr_tag    = f"lr_{lr:.0e}"
        ckpt_dir  = model_dir / lr_tag / "checkpoint_best"
        ensure_dirs(ckpt_dir)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        ).to(device)

        num_training_steps = cfg["EPOCHS"] * len(train_loader)
        num_warmup_steps   = int(cfg["WARMUP_RATIO"] * num_training_steps)

        from transformers import get_linear_schedule_with_warmup
        optimizer = torch.optim.AdamW(model.parameters(),
                                      lr=lr, weight_decay=cfg["WEIGHT_DECAY"])
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps, num_training_steps
        )
        scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

        best_val_f1   = -1.0
        best_state    = None
        patience_cnt  = 0
        history       = []

        for epoch in range(1, cfg["EPOCHS"] + 1):
            t0       = time.time()
            train_l  = train_one_epoch(model, train_loader, optimizer, scheduler,
                                       criterion, device, scaler, use_fp16)
            val_l, val_f1, _, _, _ = evaluate(model, val_loader, criterion,
                                              device, id2label)
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:02d} | train_loss={train_l:.4f} "
                  f"val_loss={val_l:.4f} val_macro_f1={val_f1:.4f} "
                  f"({elapsed:.0f}s)")
            history.append({"epoch": epoch, "train_loss": train_l,
                             "val_loss": val_l, "val_macro_f1": val_f1})

            if val_f1 > best_val_f1:
                best_val_f1  = val_f1
                best_state   = copy.deepcopy(model.state_dict())
                patience_cnt = 0
                # save checkpoint
                model.load_state_dict(best_state)
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
                print(f"  ✓ New best val macro-F1={best_val_f1:.4f} saved.")
            else:
                patience_cnt += 1
                if patience_cnt >= cfg["EARLY_STOPPING_PATIENCE"]:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

        grid_results.append({
            "lr"          : lr,
            "lr_tag"      : lr_tag,
            "best_val_f1" : best_val_f1,
            "history"     : history,
        })
        del model
        torch.cuda.empty_cache()

    # ── Pick best LR ───────────────────────────────────────────
    best_entry = max(grid_results, key=lambda x: x["best_val_f1"])
    best_lr    = best_entry["lr"]
    best_lr_tag = best_entry["lr_tag"]
    print(f"\n[{model_name}] Best LR = {best_lr} "
          f"(val macro-F1={best_entry['best_val_f1']:.4f})")

    # Save grid summary
    summary_path = model_dir / "grid_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"model": model_name,
                   "best_lr": best_lr,
                   "best_lr_tag": best_lr_tag,
                   "grid": grid_results}, f, indent=2)
    print(f"  Grid summary → {summary_path}")

    # ── Evaluate on test set with best-lr checkpoint ────────────
    best_ckpt = model_dir / best_lr_tag / "checkpoint_best"
    print(f"\n[{model_name}] Evaluating test with {best_ckpt}")
    test_tokenizer = AutoTokenizer.from_pretrained(str(best_ckpt))
    test_model     = AutoModelForSequenceClassification.from_pretrained(
        str(best_ckpt)
    ).to(device)

    # Rebuild test loader with (possibly same) tokenizer from checkpoint
    test_ds_final  = TDDataset(test_texts, test_labels, test_tokenizer,
                               cfg["MAX_LENGTH"])
    test_loader_f  = DataLoader(test_ds_final, batch_size=cfg["BATCH_SIZE"]*2,
                                shuffle=False, num_workers=cfg["NUM_WORKERS"])
    crit_no_weight = nn.CrossEntropyLoss()
    _, test_f1, preds, true_l, probs = evaluate(
        test_model, test_loader_f, crit_no_weight, device, id2label)

    label_names = [id2label[i] for i in range(num_classes)]
    report      = classification_report(true_l, preds,
                                        target_names=label_names,
                                        output_dict=True, zero_division=0)
    cm          = confusion_matrix(true_l, preds).tolist()

    metrics = {
        "model"        : model_name,
        "best_lr"      : best_lr,
        "test_macro_f1": test_f1,
        "classification_report": report,
        "confusion_matrix"     : cm,
        "label_names"  : label_names,
    }
    metrics_path = model_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Test metrics  → {metrics_path}")
    print(f"  Test macro-F1 = {test_f1:.4f}")

    # ── Save test predictions ────────────────────────────────────
    pred_df = pd.DataFrame({
        "id"        : range(len(true_l)),
        "true_label": [id2label[l] for l in true_l],
        "pred_label": [id2label[p] for p in preds],
        "p_pred"    : [probs[i][preds[i]] for i in range(len(preds))],
    })
    # Add prob columns per class
    for c_idx, c_name in id2label.items():
        pred_df[f"prob_{c_name}"] = probs[:, c_idx]

    preds_path = model_dir / "test_predictions.csv"
    pred_df.to_csv(preds_path, index=False)
    print(f"  Test preds    → {preds_path}")

    del test_model
    torch.cuda.empty_cache()
    return best_lr, best_lr_tag


# ────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────
def main():
    cfg  = CONFIG
    seed = cfg["SEED"]
    set_seed(seed)
    print(f"Device: {get_device()}")

    # ── Load data ───────────────────────────────────────────────
    df = load_dataframe(cfg["DATA_PATH"])
    df = df.dropna(subset=[cfg["TEXT_COL"], cfg["LABEL_COL"]])
    df[cfg["TEXT_COL"]] = df[cfg["TEXT_COL"]].astype(str)
    print(f"Label distribution:\n{df[cfg['LABEL_COL']].value_counts()}\n")

    # ── Encode labels ───────────────────────────────────────────
    label2id, id2label = build_label_maps(df[cfg["LABEL_COL"]])
    print(f"Labels ({len(label2id)}): {list(label2id.keys())}")
    y = encode_labels(df[cfg["LABEL_COL"]], label2id)

    # ── Stratified split: train / val / test ────────────────────
    indices    = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(
        indices, test_size=cfg["TEST_SIZE"], stratify=y, random_state=seed)
    y_trainval = y[idx_trainval]

    val_frac = cfg["VAL_SIZE"] / (1.0 - cfg["TEST_SIZE"])
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_frac, stratify=y_trainval, random_state=seed)

    texts = df[cfg["TEXT_COL"]].values
    train_texts  = texts[idx_train]
    val_texts    = texts[idx_val]
    test_texts   = texts[idx_test]
    train_labels = y[idx_train]
    val_labels   = y[idx_val]
    test_labels  = y[idx_test]

    print(f"Split sizes → train={len(train_texts)}, "
          f"val={len(val_texts)}, test={len(test_texts)}")

    # ── Save split indices (for later use by explain / faithfulness) ─
    ensure_dirs(cfg["OUTPUT_ROOT"])
    split_info = {
        "idx_train"  : idx_train.tolist(),
        "idx_val"    : idx_val.tolist(),
        "idx_test"   : idx_test.tolist(),
        "label2id"   : label2id,
        "id2label"   : {int(k): v for k, v in id2label.items()},
        "label_names": [id2label[i] for i in range(len(id2label))],
    }
    split_path = Path(cfg["OUTPUT_ROOT"]) / "split_info.json"
    with open(split_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"Split info → {split_path}")

    # ── Class weights (on train) ─────────────────────────────────
    num_classes   = len(label2id)
    class_weights = compute_class_weights(
        train_labels, num_classes, cfg["CLASS_WEIGHT_EPS"])

    # ── Grid search for each model ───────────────────────────────
    for model_name in cfg["MODELS"]:
        print(f"\n{'='*60}")
        print(f"MODEL: {model_name}")
        print('='*60)
        run_gridsearch_for_model(
            model_name, cfg,
            train_texts, val_texts, test_texts,
            train_labels, val_labels, test_labels,
            class_weights, id2label,
        )

    print("\n[train_gridsearch.py] ALL DONE.")


if __name__ == "__main__":
    main()
