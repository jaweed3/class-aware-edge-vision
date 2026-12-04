from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.compression.pruning import prune_model_depgraph
from src.compression.ptq import export_onnx, quantize_ort_static
from src.data.poultry import build_datasets, make_calibration_loader
from src.eval.metrics import evaluate_onnx_model, evaluate_torch_model
from src.models.factory import build_model
from src.utils.tracker import ExperimentTracker


DEFAULT_CKPTS = {
    "mobilenetv2": "checkpoints/poultry_fp32/mobilenetv2_gate0.pth",
    "efficientnet_b0": "checkpoints/poultry_fp32/efficientnet_b0_gate0.pth",
    "mobilevit_s": "checkpoints/poultry_fp32/mobilevit_s_sterile.pth",
}


def finetune(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    classes: list[str],
    minority: str,
    epochs: int,
    lr: float,
    device: torch.device,
) -> nn.Module:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_m = evaluate_torch_model(model, val_loader, classes, minority, device)
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/poultry.yaml")
    parser.add_argument("--archs", nargs="+", default=["mobilenetv2", "efficientnet_b0"])
    parser.add_argument("--methods", nargs="+", default=["l1", "l2", "taylor"])
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.3, 0.5])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", default="results/fase1_pruning.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = build_datasets(
        cfg["dataset"]["root"],
        img_size=cfg["dataset"]["img_size"],
        mean=tuple(cfg["dataset"]["normalize"]["mean"]),
        std=tuple(cfg["dataset"]["normalize"]["std"]),
    )
    classes = ds["test"].classes
    minority = cfg["dataset"]["minority_class"]

    train_loader = DataLoader(ds["train"], batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    calib_loader = make_calibration_loader(
        ds["train_eval"],
        num_samples=64,
        batch_size=8,
        strategy="random",
        seed=cfg["project"]["seed"],
        num_workers=0,
    )

    tracker = ExperimentTracker("fase1_pruning_baseline")
    results: list[dict] = []
    md_rows: list[list[str]] = []

    for arch in args.archs:
        ckpt = Path(DEFAULT_CKPTS[arch])
        if not ckpt.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt}")
            continue

        base_model = build_model(arch, num_classes=len(classes), pretrained=False, checkpoint=ckpt)
        base_params = sum(p.numel() for p in base_model.parameters())

        for sparsity in args.sparsities:
            for method in args.methods:
                model = copy.deepcopy(base_model)
                model = prune_model_depgraph(
                    model,
                    arch=arch,
                    method=method,
                    sparsity=sparsity,
                    grad_loader=calib_loader,
                    num_classes=len(classes),
                    img_size=cfg["dataset"]["img_size"],
                    device=device,
                )
                pruned_params = sum(p.numel() for p in model.parameters())
                model = finetune(
                    model,
                    train_loader,
                    val_loader,
                    classes,
                    minority,
                    epochs=args.epochs,
                    lr=cfg["pruning"]["finetune_lr"],
                    device=device,
                )
                fp32_m = evaluate_torch_model(model, test_loader, classes, minority, device)

                fp32_onnx = export_onnx(
                    model,
                    f"results/onnx/{arch}_{method}_s{int(sparsity*100)}_fp32.onnx",
                    img_size=cfg["dataset"]["img_size"],
                )
                int8_onnx = Path(f"results/onnx/{arch}_{method}_s{int(sparsity*100)}_int8.onnx")
                quantize_ort_static(fp32_onnx, int8_onnx, calib_loader, method="minmax", per_channel=True)
                int8_m = evaluate_onnx_model(int8_onnx, test_loader, classes, minority)
                size_mb = round(int8_onnx.stat().st_size / (1024 * 1024), 3)

                print(
                    f"[{arch} | s={sparsity:.1f} | {method:14s}] "
                    f"params={pruned_params}/{base_params} ({pruned_params/base_params:.1%}) | "
                    f"FP32 acc={fp32_m['accuracy']:.4f} f1={fp32_m['macro_f1']:.4f} {minority}_rec={fp32_m['minority_recall']:.4f} | "
                    f"INT8 acc={int8_m['accuracy']:.4f} f1={int8_m['macro_f1']:.4f} {minority}_rec={int8_m['minority_recall']:.4f}"
                )

                tracker.log_run(
                    run_name=f"{arch}_{method}_s{int(sparsity*100)}",
                    params={
                        "arch": arch, "method": method, "sparsity": sparsity,
                        "pruned_params": pruned_params, "base_params": base_params,
                        "finetune_epochs": args.epochs,
                    },
                    metrics={
                        "fp32_accuracy": fp32_m["accuracy"],
                        "fp32_macro_f1": fp32_m["macro_f1"],
                        "fp32_minority_recall": fp32_m["minority_recall"],
                        "int8_accuracy": int8_m["accuracy"],
                        "int8_macro_f1": int8_m["macro_f1"],
                        "int8_minority_recall": int8_m["minority_recall"],
                        "int8_size_mb": size_mb,
                    },
                    tags={"phase": "fase1_pruning"},
                )
                results.append({
                    "arch": arch, "method": method, "sparsity": sparsity,
                    "params": pruned_params, "base_params": base_params,
                    "int8_size_mb": size_mb, "fp32": fp32_m, "int8": int8_m,
                })
                md_rows.append([
                    arch, f"{sparsity:.1f}", method,
                    f"{pruned_params/base_params:.1%}", f"{size_mb:.2f} MB",
                    f"{fp32_m['accuracy']:.4f}", f"{fp32_m['minority_recall']:.4f}",
                    f"{int8_m['accuracy']:.4f}", f"{int8_m['minority_recall']:.4f}",
                ])
                del model
                gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))

    report_path = tracker.write_markdown_report(
        filename_prefix="fase1_pruning",
        title="Fase 1: DepGraph Pruning Baseline + INT8 (Poultry Sterile Split)",
        headers=["Arch", "Sparsity", "Method", "Active Params", "INT8 Size", "FP32 Acc", f"FP32 {minority.upper()} Rec", "INT8 Acc", f"INT8 {minority.upper()} Rec"],
        rows=md_rows,
        notes=[f"Fine-tune epochs: {args.epochs}, lr: {cfg['pruning']['finetune_lr']}", f"JSON artifact: `{out_path}`"],
    )
    print(f"\nSaved JSON: {out_path}\nSaved Report: {report_path}")


if __name__ == "__main__":
    main()
