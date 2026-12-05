from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.compression.class_weighted_ptq import quantize_class_weighted_static
from src.compression.pruning import prune_model_depgraph
from src.compression.ptq import export_onnx, quantize_ort_static
from src.data.poultry import build_datasets, class_counts, make_calibration_loader
from src.eval.metrics import evaluate_onnx_model, evaluate_torch_model
from src.models.factory import build_model
from src.utils.tracker import ExperimentTracker


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_ckpt(ds_name: str, arch: str) -> Path:
    if ds_name == "poultry_sterile" and arch in ("mobilenetv2", "efficientnet_b0"):
        p = Path(f"checkpoints/poultry_fp32/{arch}_gate0.pth")
        if p.exists():
            return p
    return Path(f"checkpoints/{ds_name}_fp32/{arch}_sterile.pth")


def finetune_tracked(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    classes: list[str],
    minority: str,
    epochs: int,
    lr: float,
    device: torch.device,
    tracker: ExperimentTracker,
) -> nn.Module:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_items = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            n_items += x.size(0)
        scheduler.step()

        val_m = evaluate_torch_model(model, val_loader, classes, minority, device)
        tracker.log_step_metrics(
            {
                "train_loss": total_loss / max(1, n_items),
                "val_accuracy": val_m["accuracy"],
                "val_balanced_accuracy": val_m["balanced_accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "val_gmean": val_m["gmean"],
                "val_mcc": val_m["mcc"],
                "val_worst_class_recall": val_m["worst_class_recall"],
                "val_minority_recall": val_m["minority_recall"],
            },
            step=epoch,
        )
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--archs", nargs="+", default=["mobilenetv2"])
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--calib-per-class", type=int, default=None)
    parser.add_argument("--prune-methods", nargs="+", default=["taylor", "minimax_taylor"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    calib_per_class = args.calib_per_class if args.calib_per_class is not None else int(cfg.get("calibration", {}).get("samples_per_class", 16))
    ds_name = cfg["dataset"]["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = build_datasets(
        cfg["dataset"]["root"],
        img_size=cfg["dataset"]["img_size"],
        mean=tuple(cfg["dataset"]["normalize"]["mean"]),
        std=tuple(cfg["dataset"]["normalize"]["std"]),
    )
    classes = ds["test"].classes
    minority = cfg["dataset"]["minority_class"]
    counts = class_counts(ds["train_eval"])

    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    tracker = ExperimentTracker(f"fase3_{ds_name}_ablation")
    results: list[dict] = []
    md_rows: list[list[str]] = []

    for arch in args.archs:
        ckpt = resolve_ckpt(ds_name, arch)
        base_model = build_model(arch, num_classes=len(classes), pretrained=False, checkpoint=ckpt)
        base_params = sum(p.numel() for p in base_model.parameters())

        for seed in args.seeds:
            set_seed(seed)
            train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
            calib_loader = make_calibration_loader(
                ds["train_eval"], num_samples=128, batch_size=16, strategy="random", seed=seed, num_workers=0
            )
            minimax_grad_loader = make_calibration_loader(
                ds["train_eval"], num_samples=128, batch_size=16, strategy="balanced", seed=seed, num_workers=0
            )

            for prune_method in args.prune_methods:
                run_tag = f"{ds_name}_{arch}_{prune_method}_s{int(args.sparsity*100)}_seed{seed}"
                with tracker.start_run(
                    run_name=run_tag,
                    params={
                        "dataset": ds_name, "arch": arch, "prune_method": prune_method,
                        "sparsity": args.sparsity, "seed": seed, "epochs": args.epochs, "gamma": args.gamma,
                        "calib_per_class": calib_per_class,
                    },
                    tags={"phase": "fase3_generalization"},
                ):
                    model = copy.deepcopy(base_model)
                    grad_loader = minimax_grad_loader if prune_method == "minimax_taylor" else calib_loader
                    model = prune_model_depgraph(
                        model, arch=arch, method=prune_method, sparsity=args.sparsity,
                        grad_loader=grad_loader, num_classes=len(classes),
                        img_size=cfg["dataset"]["img_size"], device=device,
                    )
                    pruned_params = sum(p.numel() for p in model.parameters())
                    model = finetune_tracked(
                        model, train_loader, val_loader, classes, minority,
                        epochs=args.epochs, lr=cfg["pruning"]["finetune_lr"],
                        device=device, tracker=tracker,
                    )
                    fp32_m = evaluate_torch_model(model, test_loader, classes, minority, device)
                    fp32_onnx = export_onnx(model, f"results/onnx/{run_tag}_fp32.onnx", img_size=cfg["dataset"]["img_size"])
                    del model
                    gc.collect()

                    for calib in ["minmax", "cw_mse"]:
                        int8_onnx = Path(f"results/onnx/{run_tag}_{calib}_int8.onnx")
                        if calib == "minmax":
                            quantize_ort_static(fp32_onnx, int8_onnx, calib_loader, method="minmax", per_channel=True)
                        else:
                            quantize_class_weighted_static(
                                fp32_onnx, int8_onnx, ds["train_eval"], counts,
                                gamma=args.gamma, samples_per_class=calib_per_class, batch_size=8, per_channel=True, seed=seed
                            )
                        int8_m = evaluate_onnx_model(int8_onnx, test_loader, classes, minority)
                        size_mb = round(int8_onnx.stat().st_size / (1024 * 1024), 3)

                        print(
                            f"[{ds_name} | {arch} | seed={seed} | s={args.sparsity:.1f} | {prune_method:14s} | {calib:6s}] "
                            f"INT8 acc={int8_m['accuracy']:.4f} bal_acc={int8_m['balanced_accuracy']:.4f} "
                            f"macro_f1={int8_m['macro_f1']:.4f} gmean={int8_m['gmean']:.4f} mcc={int8_m['mcc']:.4f} "
                            f"min_rec={int8_m['minority_recall']:.4f} worst_rec={int8_m['worst_class_recall']:.4f}"
                        )
                        tracker.log_final_metrics({
                            f"int8_{calib}_accuracy": int8_m["accuracy"],
                            f"int8_{calib}_balanced_accuracy": int8_m["balanced_accuracy"],
                            f"int8_{calib}_macro_f1": int8_m["macro_f1"],
                            f"int8_{calib}_gmean": int8_m["gmean"],
                            f"int8_{calib}_mcc": int8_m["mcc"],
                            f"int8_{calib}_minority_recall": int8_m["minority_recall"],
                            f"int8_{calib}_worst_class_recall": int8_m["worst_class_recall"],
                            "fp32_macro_f1": fp32_m["macro_f1"],
                            "fp32_minority_recall": fp32_m["minority_recall"],
                            "pruned_params": pruned_params,
                        })
                        results.append({
                            "dataset": ds_name, "arch": arch, "seed": seed, "sparsity": args.sparsity,
                            "prune_method": prune_method, "calib": calib, "calib_per_class": calib_per_class,
                            "params": pruned_params, "base_params": base_params, "size_mb": size_mb,
                            "fp32": fp32_m, "int8": int8_m,
                        })
                        md_rows.append([
                            arch, str(seed), f"{args.sparsity:.1f}", prune_method, calib,
                            f"{pruned_params/base_params:.1%}", f"{size_mb:.2f} MB",
                            f"{int8_m['accuracy']:.4f}", f"{int8_m['balanced_accuracy']:.4f}",
                            f"{int8_m['macro_f1']:.4f}", f"{int8_m['gmean']:.4f}",
                            f"{int8_m['mcc']:.4f}", f"{int8_m['minority_recall']:.4f}",
                            f"{int8_m['worst_class_recall']:.4f}",
                        ])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    report_path = tracker.write_markdown_report(
        filename_prefix=f"fase3_{ds_name}",
        title=f"Fase 3 Generalization Ablation: {ds_name}",
        headers=["Arch", "Seed", "Sparsity", "Pruning", "Calib", "Active Params", "Size", "Acc", "Bal-Acc", "Macro-F1", "G-Mean", "MCC", f"{minority} Rec", "Worst Rec"],
        rows=md_rows,
        notes=[f"gamma={args.gamma}, epochs={args.epochs}, calib_per_class={calib_per_class}"],
    )
    print(f"\nSaved JSON: {out_path}\nSaved Report: {report_path}")


if __name__ == "__main__":
    main()
