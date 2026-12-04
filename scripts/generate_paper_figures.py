from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from src.compression.pruning import prune_model_depgraph
from src.data.poultry import build_datasets, make_calibration_loader
from src.models.factory import build_model
from src.utils.tracker import ExperimentTracker


def compute_gradcam(model: torch.nn.Module, target_layer: torch.nn.Module, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Compute vanilla Grad-CAM heatmap normalized to [0, 1]."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        model.zero_grad()
        logits = model(x)
        score = logits[0, class_idx]
        score.backward()
        act = activations[0][0]      # (C, H, W)
        grad = gradients[0][0]       # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        return cam.cpu().numpy()
    finally:
        h1.remove()
        h2.remove()


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    img = tensor.cpu().numpy() * std + mean
    img = np.clip(img, 0.0, 1.0).transpose(1, 2, 0)
    return img


def make_gradcam_grid(
    ds_name: str,
    ds_root: str,
    ckpt_path: str,
    minority_cls: str,
    out_png: Path,
    device: torch.device,
) -> None:
    ds = build_datasets(ds_root)
    classes = ds["test"].classes
    min_idx = classes.index(minority_cls)
    calib_loader = make_calibration_loader(ds["train_eval"], num_samples=64, batch_size=8, strategy="random", seed=42)

    base_model = build_model("mobilenetv2", num_classes=len(classes), pretrained=False, checkpoint=ckpt_path).to(device)
    m_taylor = prune_model_depgraph(copy.deepcopy(base_model), "mobilenetv2", "taylor", 0.5, calib_loader, len(classes), device=device)
    m_minimax = prune_model_depgraph(copy.deepcopy(base_model), "mobilenetv2", "minimax_taylor", 0.5, calib_loader, len(classes), device=device)

    # Pick 3 minority test images
    test_ds = ds["test"]
    min_indices = [i for i, y in enumerate(test_ds.targets) if y == min_idx][:3]

    fig, axes = plt.subplots(len(min_indices), 4, figsize=(12, 3 * len(min_indices)))
    col_titles = ["Original (Minority)", "FP32 Baseline", "Taylor s=0.5", "Minimax Taylor s=0.5"]

    for r_idx, sample_idx in enumerate(min_indices):
        x_cpu, _ = test_ds[sample_idx]
        x = x_cpu.unsqueeze(0).to(device)
        rgb = denormalize(x_cpu)

        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 0].axis("off")
        if r_idx == 0:
            axes[r_idx, 0].set_title(col_titles[0], fontsize=10, fontweight="bold")

        for c_idx, mdl in enumerate([base_model, m_taylor, m_minimax], start=1):
            cam = compute_gradcam(mdl, mdl.features[-1], x, min_idx)
            cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)) / 255.0
            axes[r_idx, c_idx].imshow(rgb)
            axes[r_idx, c_idx].imshow(cam_resized, cmap="jet", alpha=0.45)
            axes[r_idx, c_idx].axis("off")
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_titles[c_idx], fontsize=10, fontweight="bold")

    fig.suptitle(f"Grad-CAM Minority Lesion Localization ({ds_name}: {minority_cls})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png}")


def plot_cm_comparison(json_path: str, title: str, out_png: Path) -> None:
    rows = json.loads(Path(json_path).read_text())
    base_row = next(r for r in rows if r["prune_method"] == "taylor" and r["calib"] == "minmax")
    ours_row = next(r for r in rows if r["prune_method"] == "taylor" and r["calib"] == "cw_mse")
    classes = list(base_row["int8"]["per_class_recall"].keys())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, r, sub in [
        (axes[0], base_row, f"Baseline: Taylor + MinMax\n(MinRec={base_row['int8']['minority_recall']:.2%}, BalAcc={base_row['int8'].get('balanced_accuracy', 0):.2%})"),
        (axes[1], ours_row, f"Ours: Taylor + CW-MSE\n(MinRec={ours_row['int8']['minority_recall']:.2%}, BalAcc={ours_row['int8'].get('balanced_accuracy', 0):.2%})"),
    ]:
        cm = np.array(r["int8"]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_title(sub, fontsize=9, fontweight="bold")
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = cm_norm[i, j]
                if len(classes) <= 9:
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=7)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    figs: list[Path] = []

    p1 = Path("reports/figures/gradcam_poultry_ncd.png")
    make_gradcam_grid("Poultry Sterile", "data/poultry_sterile", "checkpoints/poultry_fp32/mobilenetv2_gate0.pth", "ncd", p1, device)
    figs.append(p1)

    p2 = Path("reports/figures/gradcam_appleleaf9_grey_spot.png")
    make_gradcam_grid("AppleLeaf9", "data/appleleaf9", "checkpoints/appleleaf9_fp32/mobilenetv2_sterile.pth", "grey_spot", p2, device)
    figs.append(p2)

    p3 = Path("reports/figures/cm_poultry_eb0_s30.png")
    plot_cm_comparison("results/fase2_ablation_eb0_s30.json", "Poultry EfficientNet-B0 (s=0.3, INT8): Confusion Matrix Recovery", p3)
    figs.append(p3)

    p4 = Path("reports/figures/cm_appleleaf9_eb0_s30.png")
    plot_cm_comparison("results/fase3_appleleaf9_eb0_s30.json", "AppleLeaf9 EfficientNet-B0 (s=0.3, INT8): Confusion Matrix Recovery", p4)
    figs.append(p4)

    tracker = ExperimentTracker("paper_figures_gradcam")
    tracker.log_run(
        run_name="gradcam_and_cm_figures",
        params={"datasets": "poultry_sterile,appleleaf9", "arch": "mobilenetv2,efficientnet_b0"},
        metrics={"num_figures": len(figs)},
        artifacts=figs,
        tags={"phase": "paper_figures"},
    )
    print("All figures logged to MLflow!")


if __name__ == "__main__":
    main()
