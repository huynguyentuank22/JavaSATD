# run_all.py
# ----------------------------------------------------------------
# Orchestrator: runs the full pipeline sequentially.
#   1. train_gridsearch.py  (for all 3 model backbones)
#   2. explain_ig.py        (for each model)
#   3. faithfulness_eval.py (for each model)
#
# How to run on Kaggle:
#   !python run_all.py
#
# Toggle individual stages with the CONFIG.RUN_* flags below.
# No argparse – edit CONFIG directly.
# ----------------------------------------------------------------

import sys, importlib, traceback
from pathlib import Path

# Allow same-dir imports
sys.path.insert(0, str(Path(__file__).parent))

# ════════════════════════════════════════════════════════════════
# CONFIG  –  edit flags and shared settings here
# ════════════════════════════════════════════════════════════════
CONFIG = {
    # ── Stage flags ─────────────────────────────────────────────
    "RUN_TRAIN"       : True,
    "RUN_EXPLAIN"     : True,
    "RUN_FAITHFULNESS": True,

    # ── Models to run ────────────────────────────────────────────
    "MODELS": [
        "bert-base-uncased",
        "roberta-base",
        "deberta-base",
    ],

    # ── Shared paths ─────────────────────────────────────────────
    "DATA_PATH"  : "/kaggle/input/datasets/mclannguyn/java-comment/technical_debt_preprocessed.parquet",
    "OUTPUT_ROOT": "/kaggle/working/",

    # ── Training overrides (None = use defaults in train_gridsearch.py) ──
    "TRAIN_OVERRIDES": {
        # "EPOCHS": 5,
        # "BATCH_SIZE": 8,
    },

    # ── Explain overrides ────────────────────────────────────────
    "EXPLAIN_OVERRIDES": {
        # "EXPLAIN_N": 200,
    },

    # ── Faithfulness overrides ───────────────────────────────────
    "FAITHFULNESS_OVERRIDES": {
        # "FAITHFULNESS_N": 200,
    },
}
# ════════════════════════════════════════════════════════════════


def run_stage(module_name: str, override_config: dict):
    """
    Import a pipeline module, patch its CONFIG with overrides, then
    call its main() function.
    """
    print(f"\n{'━'*60}")
    print(f"  STAGE: {module_name}")
    print(f"{'━'*60}\n")

    # Fresh import (handles repeated calls within same process)
    if module_name in sys.modules:
        mod = importlib.reload(sys.modules[module_name])
    else:
        mod = importlib.import_module(module_name)

    if override_config:
        mod.CONFIG.update(override_config)
        print(f"  Applied overrides: {override_config}")

    mod.main()


def main():
    cfg = CONFIG

    # ── Shared path overrides pushed into each sub-module ────────
    base_overrides = {
        "DATA_PATH"  : cfg["DATA_PATH"],
        "OUTPUT_ROOT": cfg["OUTPUT_ROOT"],
    }

    # ── 1. Training ──────────────────────────────────────────────
    if cfg["RUN_TRAIN"]:
        train_overrides = {
            **base_overrides,
            "MODELS": cfg["MODELS"],
            **cfg.get("TRAIN_OVERRIDES", {}),
        }
        run_stage("train_gridsearch", train_overrides)

    # ── 2. Explain + 3. Faithfulness  (per model) ─────────────
    for model_name in cfg["MODELS"]:
        print(f"\n{'═'*60}")
        print(f"  BACKBONE: {model_name}")
        print(f"{'═'*60}")

        if cfg["RUN_EXPLAIN"]:
            explain_overrides = {
                **base_overrides,
                "MODEL_NAME": model_name,
                **cfg.get("EXPLAIN_OVERRIDES", {}),
            }
            run_stage("explain_ig", explain_overrides)

        if cfg["RUN_FAITHFULNESS"]:
            faith_overrides = {
                **base_overrides,
                "MODEL_NAME": model_name,
                **cfg.get("FAITHFULNESS_OVERRIDES", {}),
            }
            run_stage("faithfulness_eval", faith_overrides)

    print(f"\n{'═'*60}")
    print("  [run_all.py] FULL PIPELINE COMPLETE.")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
