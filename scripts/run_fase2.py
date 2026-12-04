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

from src.compression.class_weighted_ptq import quantize_class_weighted_static
from src.compression.pruning import prune_model_depgraph
from src.compression.ptq import export_onnx, quantize_ort_static
from src.data.poultry import build_datasets, class_counts, make_calibration_loader
from src.eval.metrics import evaluate_onnx_model, evaluate_torch_model
from src.models.factory import build_model
from src.utils.tracker import ExperimentTracker


DEFAULT_CKPTS = {
    "mobilenetv2": "checkpoints/poultry_fp32/mobilenetv2_gate0.pth",
    "efficientnet_b0": "checkpoints/poultry_fp32/efficientnet_b0_gate0.pth",
    "mobilevit_s": "checkpoints/poultry_fp32/mobilevit_s_sterile.pth",
}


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
                "val_macro_f1": val_m["macro_f1"],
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
    parser.add_argument("--config", default="configs/poultry.yaml")
    parser.add_argument("--mode", choices=["ptq_only", "ablation"], default="ablation")
    parser.add_argument("--archs", nargs="+", default=["mobilenetv2", "efficientnet_b0"])
    parser.add_argument("--sparsities", nargs="+", type=float, default=[0.5])
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--out", default="results/fase2_ablation.json")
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
    counts = class_counts(ds["train_eval"])

    train_loader = DataLoader(ds["train"], batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(ds["val"], batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    calib_loader = make_calibration_loader(
        ds["train_eval"], num_samples=64, batch_size=8, strategy="random", seed=cfg["project"]["seed"], num_workers=0
    )

    tracker = ExperimentTracker(f"fase2_{args.mode}")
    results: list[dict] = []
    md_rows: list[list[str]] = []

    if args.mode == "ptq_only":
        for arch in args.archs:
            ckpt = Path(DEFAULT_CKPTS[arch])
            model = build_model(arch, num_classes=len(classes), pretrained=False, checkpoint=ckpt)
            fp32_m = evaluate_torch_model(model, test_loader, classes, minority, device)
            fp32_onnx = export_onnx(model, f"results/onnx/{arch}_fp32.onnx", img_size=cfg["dataset"]["img_size"])
            del model
            gc.collect()

            for calib in ["minmax", "percentile", "cw_mse"]:
                int8_onnx = Path(f"results/onnx/{arch}_int8_{calib}_fase2.onnx")
                if calib in ("minmax", "percentile"):
                    quantize_ort_static(fp32_onnx, int8_onnx, calib_loader, method=calib, per_channel=True)
                else:
                    quantize_class_weighted_static(
                        fp32_onnx, int8_onnx, ds["train_eval"], counts,
                        gamma=args.gamma, samples_per_class=16, batch_size=8, per_channel=True, seed=cfg["project"]["seed"]
                    )
                m = evaluate_onnx_model(int8_onnx, test_loader, classes, minority)
                delta = m["minority_recall"] - fp32_m["minority_recall"]
                print(f"[{arch} | {calib:10s}] acc={m['accuracy']:.4f} | macro_f1={m['macro_f1']:.4f} | {minority}_rec={m['minority_recall']:.4f} ({delta:+.4f})")
                tracker.log_run(
                    run_name=f"{arch}_{calib}",
                    params={"arch": arch, "calib": calib, "gamma": args.gamma},
                    metrics={"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "minority_recall": m["minority_recall"], "delta_minority_recall": delta},
                    tags={"phase": "fase2_ptq_only"},
                )
                results.append({"arch": arch, "calib": calib, "fp32": fp32_m, "int8": m})
                md_rows.append([arch, calib, f"{fp32_m['accuracy']:.4f}", f"{fp32_m['minority_recall']:.4f}", f"{m['accuracy']:.4f}", f"{m['macro_f1']:.4f}", f"{m['minority_recall']:.4f}", f"{delta:+.4f}"])

        report_path = tracker.write_markdown_report(
            filename_prefix="fase2_ptq_only",
            title="Fase 2: Class-Weighted MSE Calibration vs Baselines (Unpruned)",
            headers=["Arch", "Calibration", "FP32 Acc", f"FP32 {minority.upper()} Rec", "INT8 Acc", "INT8 Macro-F1", f"INT8 {minority.upper()} Rec", "Delta Rec"],
            rows=md_rows,
            notes=[f"gamma={args.gamma}, samples_per_class=16"],
        )
    else:
        for arch in args.archs:
            ckpt = Path(DEFAULT_CKPTS[arch])
            base_model = build_model(arch, num_classes=len(classes), pretrained=False, checkpoint=ckpt)
            base_params = sum(p.numel() for p in base_model.parameters())

            for sparsity in args.sparsities:
                for prune_method in ["taylor", "minimax_taylor"]:
                    run_tag = f"{arch}_{prune_method}_s{int(sparsity*100)}"
                    with tracker.start_run(
                        run_name=run_tag,
                        params={"arch": arch, "prune_method": prune_method, "sparsity": sparsity, "epochs": args.epochs, "gamma": args.gamma},
                        tags={"phase": "fase2_ablation"},
                    ):
                        model = copy.deepcopy(base_model)
                        model = prune_model_depgraph(
                            model, arch=arch, method=prune_method, sparsity=sparsity,
                            grad_loader=calib_loader, num_classes=len(classes),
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
                                    gamma=args.gamma, samples_per_class=16, batch_size=8, per_channel=True, seed=cfg["project"]["seed"]
                                )
                            int8_m = evaluate_onnx_model(int8_onnx, test_loader, classes, minority)
                            size_mb = round(int8_onnx.stat().st_size / (1024 * 1024), 3)
                            print(
                                f"[{arch} | s={sparsity:.1f} | {prune_method:14s} | {calib:6s}] "
                                f"params={pruned_params/base_params:.1%} | "
                                f"FP32 acc={fp32_m['accuracy']:.4f} {minority}_rec={fp32_m['minority_recall']:.4f} | "
                                f"INT8 acc={int8_m['accuracy']:.4f} macro_f1={int8_m['macro_f1']:.4f} {minority}_rec={int8_m['minority_recall']:.4f}"
                            )
                            tracker.log_final_metrics({
                                f"fp32_acc": fp32_m["accuracy"],
                                f"fp32_minority_recall": fp32_m["minority_recall"],
                                f"int8_{calib}_acc": int8_m["accuracy"],
                                f"int8_{calib}_macro_f1": int8_m["macro_f1"],
                                f"int8_{calib}_minority_recall": int8_m["minority_recall"],
                                "pruned_params": pruned_params,
                            })
                            results.append({
                                "arch": arch, "sparsity": sparsity, "prune_method": prune_method, "calib": calib,
                                "params": pruned_params, "base_params": base_params, "size_mb": size_mb,
                                "fp32": fp32_m, "int8": int8_m,
                            })
                            md_rows.append([
                                arch, f"{sparsity:.1f}", prune_method, calib,
                                f"{pruned_params/base_params:.1%}", f"{size_mb:.2f} MB",
                                f"{fp32_m['accuracy']:.4f}", f"{fp32_m['minority_recall']:.4f}",
                                f"{int8_m['accuracy']:.4f}", f"{int8_m['macro_f1']:.4f}", f"{int8_m['minority_recall']:.4f}",
                            ])

        report_path = tracker.write_markdown_report(
            filename_prefix="fase2_ablation",
            title="Fase 2: Minimax Pruning + Class-Weighted Calibration Ablation",
            headers=["Arch", "Sparsity", "Pruning", "Calibration", "Active Params", "INT8 Size", "FP32 Acc", f"FP32 {minority.upper()} Rec", "INT8 Acc", "INT8 Macro-F1", f"INT8 {minority.upper()} Rec"],
            rows=md_rows,
            notes=[f"gamma={args.gamma}, epochs={args.epochs}"],
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved JSON: {out_path}\nSaved Report: {report_path}")


if __name__ == "__main__":
    main()
