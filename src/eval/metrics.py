from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader


def compute_class_aware_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    minority_class: str = "ncd",
) -> dict[str, Any]:
    """Compute overall accuracy, macro-F1, and per-class recall/F1."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class_recall = {c: float(report[c]["recall"]) for c in classes}
    per_class_f1 = {c: float(report[c]["f1-score"]) for c in classes}

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "minority_class": minority_class,
        "minority_recall": per_class_recall[minority_class],
        "minority_f1": per_class_f1[minority_class],
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(classes)))
        ).tolist(),
        "n_samples": int(len(y_true)),
    }


@torch.no_grad()
def evaluate_torch_model(
    model: torch.nn.Module,
    loader: DataLoader,
    classes: list[str],
    minority_class: str = "ncd",
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    model.eval()
    model.to(device)
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    return compute_class_aware_metrics(y_true, y_pred, classes, minority_class)


def evaluate_onnx_model(
    onnx_path: str | Path,
    loader: DataLoader,
    classes: list[str],
    minority_class: str = "ncd",
    providers: list[str] | None = None,
) -> dict[str, Any]:
    providers = providers or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = sess.get_inputs()[0].name
    preds, targets = [], []
    for x, y in loader:
        out = sess.run(None, {input_name: x.numpy()})[0]
        preds.append(np.argmax(out, axis=1))
        targets.append(y.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    return compute_class_aware_metrics(y_true, y_pred, classes, minority_class)
