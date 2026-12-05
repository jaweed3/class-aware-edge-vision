# AGENTS.md

Guidelines for automated agents working in `class-aware-edge-vision`.

## MLflow Experiment Tracking & Curve Logging
Every training, fine-tuning, pruning, PTQ, and ablation script MUST log to `mlflow.db` via `src/utils/tracker.py` (`ExperimentTracker`) with **rich step-level curves and visual artifacts**, not just final summary metrics or model weights:

1. **Training / Fine-Tuning Runs**:
   - Log per-epoch curves using `step=epoch` for `train_loss`, `val_loss` (if computed), `val_accuracy`, `val_balanced_accuracy`, `val_macro_f1`, `val_gmean`, `val_mcc`, `val_minority_recall`, `val_worst_class_recall`, and learning rate (`lr`).
   - Log final FP32 and INT8 evaluation metrics (`final/*`), model size (`size_mb`), and parameter counts (`params`, `base_params`).
2. **Calibration / PTQ-Only / Ablation Runs (without epochs)**:
   - Log per-class recall/F1 series (e.g. `step=class_idx` sorted by class count from rarest to most frequent) and/or comparison plots (bar/line charts of variant vs. metric, confusion matrices) as MLflow artifacts (`mlflow.log_artifact`) so curves and visual diagnostics are always inspectable in the MLflow UI.
3. **Artifacts & Reproducibility**:
   - Never commit `mlflow.db` while an experiment is actively writing to it.
   - Always save structured raw JSONs under `results/` and timestamped Markdown reports under `reports/`.

## Execution & Environment
- Run scripts from repository root with `PYTHONPATH=.` and `PYTHONUNBUFFERED=1` using `.venv/bin/python`.
- Keep `configs/*.yaml`, `README.md`, `paper/main.tex`, `results/*.json`, and `reports/*.md` strictly synchronized; every reported number in the manuscript must be directly backed by committed JSON/MD artifacts.
