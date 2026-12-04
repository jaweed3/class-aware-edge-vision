from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/poultry.yaml")
    parser.add_argument("--archs", nargs="+", default=["mobilenetv2", "efficientnet_b0", "mobilevit_s"])
    parser.add_argument("--strategies", nargs="+", default=["random", "balanced"])
    parser.add_argument("--methods", nargs="+", default=["minmax", "entropy", "percentile"])
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--calib-batch", type=int, default=8)
    parser.add_argument("--out", default="results/fase1_calibration.json")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    ds = build_datasets(
        cfg["dataset"]["root"],
        img_size=cfg["dataset"]["img_size"],
        mean=tuple(cfg["dataset"]["normalize"]["mean"]),
        std=tuple(cfg["dataset"]["normalize"]["std"]),
    )
    classes = ds["test"].classes
    minority = cfg["dataset"]["minority_class"]
    test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, num_workers=2)

    tracker = ExperimentTracker("fase1_calibration_benchmark")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results: list[dict] = []
    md_rows: list[list[str]] = []

    for arch in args.archs:
        ckpt = Path(DEFAULT_CKPTS[arch])
        if not ckpt.exists():
            print(f"[SKIP] Missing checkpoint for {arch}: {ckpt}")
            continue

        model = build_model(arch, num_classes=len(classes), pretrained=False, checkpoint=ckpt)
        fp32_m = evaluate_torch_model(model, test_loader, classes, minority, device)
        print(f"\n=== {arch} FP32 === acc={fp32_m['accuracy']:.4f} | macro_f1={fp32_m['macro_f1']:.4f} | {minority}_rec={fp32_m['minority_recall']:.4f}")

        tracker.log_run(
            run_name=f"{arch}_fp32",
            params={"arch": arch, "precision": "fp32", "method": "fp32", "calib_strategy": "none"},
            metrics={
                "accuracy": fp32_m["accuracy"],
                "macro_f1": fp32_m["macro_f1"],
                "minority_recall": fp32_m["minority_recall"],
                "minority_f1": fp32_m["minority_f1"],
                **{f"recall_{c}": v for c, v in fp32_m["per_class_recall"].items()},
            },
            tags={"phase": "fase1_calibration"},
        )
        all_results.append({"arch": arch, "precision": "fp32", "method": "fp32", "calib_strategy": "none", **fp32_m})
        md_rows.append([
            arch, "fp32", "fp32", "none", "-",
            f"{fp32_m['accuracy']:.4f}", f"{fp32_m['macro_f1']:.4f}",
            f"{fp32_m['minority_recall']:.4f}", "+0.0000",
        ])

        fp32_onnx = export_onnx(model, f"results/onnx/{arch}_fp32.onnx", img_size=cfg["dataset"]["img_size"])
        del model
        gc.collect()

        for strat in args.strategies:
            calib_loader = make_calibration_loader(
                ds["train_eval"],
                num_samples=args.calib_samples,
                batch_size=args.calib_batch,
                strategy=strat,
                seed=cfg["project"]["seed"],
                num_workers=0,
            )
            for method in args.methods:
                int8_onnx = Path(f"results/onnx/{arch}_int8_{method}_{strat}.onnx")
                try:
                    quantize_ort_static(
                        fp32_onnx,
                        int8_onnx,
                        calib_loader,
                        method=method,
                        per_channel=True,
                        percentile=cfg["calibration"]["percentile"],
                    )
                    m = evaluate_onnx_model(int8_onnx, test_loader, classes, minority)
                    size_mb = round(int8_onnx.stat().st_size / (1024 * 1024), 3)
                    delta_rec = m["minority_recall"] - fp32_m["minority_recall"]
                    print(
                        f"  [{strat:8s} | {method:12s}] acc={m['accuracy']:.4f} | "
                        f"macro_f1={m['macro_f1']:.4f} | {minority}_rec={m['minority_recall']:.4f} ({delta_rec:+.4f}) | {size_mb} MB"
                    )
                    tracker.log_run(
                        run_name=f"{arch}_int8_{method}_{strat}",
                        params={
                            "arch": arch, "precision": "int8_qdq", "method": method,
                            "calib_strategy": strat, "calib_samples": args.calib_samples,
                        },
                        metrics={
                            "accuracy": m["accuracy"],
                            "macro_f1": m["macro_f1"],
                            "minority_recall": m["minority_recall"],
                            "minority_f1": m["minority_f1"],
                            "delta_minority_recall": delta_rec,
                            "size_mb": size_mb,
                            **{f"recall_{c}": v for c, v in m["per_class_recall"].items()},
                        },
                        tags={"phase": "fase1_calibration"},
                    )
                    all_results.append({
                        "arch": arch, "precision": "int8_qdq", "method": method,
                        "calib_strategy": strat, "size_mb": size_mb, **m,
                    })
                    md_rows.append([
                        arch, "int8_qdq", method, strat, f"{size_mb:.2f} MB",
                        f"{m['accuracy']:.4f}", f"{m['macro_f1']:.4f}",
                        f"{m['minority_recall']:.4f}", f"{delta_rec:+.4f}",
                    ])
                except Exception as exc:
                    print(f"  [ERROR] {arch} {strat}/{method}: {exc}")
                    md_rows.append([arch, "int8_qdq", method, strat, "ERR", "ERR", "ERR", "ERR", str(exc)[:40]])
                finally:
                    gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))

    report_path = tracker.write_markdown_report(
        filename_prefix="fase1_calibration",
        title="Fase 1: Modern Calibration Benchmark (Poultry Sterile Split)",
        headers=["Arch", "Precision", "Method", "Calib Sampling", "Size", "Acc", "Macro-F1", f"{minority.upper()} Recall", "Delta Rec"],
        rows=md_rows,
        notes=[
            f"Calib samples: {args.calib_samples}, batch: {args.calib_batch}, per_channel=True, QuantFormat=QDQ",
            f"JSON artifact: `{out_path}`",
        ],
    )
    print(f"\nSaved JSON: {out_path}\nSaved Report: {report_path}")


if __name__ == "__main__":
    main()
