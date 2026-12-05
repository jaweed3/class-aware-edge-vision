from __future__ import annotations

import gc
import json
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    create_calibrator,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader, Subset

from src.compression.ptq import TorchCalibrationDataReader, quantize_ort_static
from src.data.poultry import build_datasets, class_counts, make_calibration_loader
from src.eval.metrics import evaluate_onnx_model
from src.utils.tracker import ExperimentTracker


def collect_per_class_ranges(
    pre_onnx: Path,
    dataset,
    seed: int,
    samples_per_class: int = 16,
) -> tuple[dict[int, dict[str, tuple[float, float]]], list[int], dict[str, tuple[float, float]]]:
    """Collect per-class 99.9% percentile ranges and global random percentile ranges once per model."""
    sess = ort.InferenceSession(str(pre_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    del sess

    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    n_classes = len(dataset.classes)

    per_class_ranges: dict[int, dict[str, tuple[float, float]]] = {}
    all_idx: list[int] = []

    for k in range(n_classes):
        c_idx = np.where(targets == k)[0]
        take = min(samples_per_class, len(c_idx))
        chosen = rng.choice(c_idx, size=take, replace=False).tolist()
        all_idx.extend(chosen)

        loader_k = DataLoader(Subset(dataset, chosen), batch_size=8, shuffle=False, num_workers=0)
        cal = create_calibrator(
            str(pre_onnx),
            None,
            calibrate_method=CalibrationMethod.Percentile,
            extra_options={"num_bins": 2048, "percentile": 99.9},
        )
        cal.collect_data(TorchCalibrationDataReader(loader_k, input_name=input_name))
        td = cal.compute_data().data
        per_class_ranges[k] = {t: (float(v.lowest), float(v.highest)) for t, v in td.items()}

    g_loader = make_calibration_loader(dataset, num_samples=128, batch_size=16, strategy="random", seed=seed, num_workers=0)
    cal_g = create_calibrator(
        str(pre_onnx),
        None,
        calibrate_method=CalibrationMethod.Percentile,
        extra_options={"num_bins": 2048, "percentile": 99.9},
    )
    cal_g.collect_data(TorchCalibrationDataReader(g_loader, input_name=input_name))
    td_g = cal_g.compute_data().data
    global_ranges = {t: (float(v.lowest), float(v.highest)) for t, v in td_g.items()}

    return per_class_ranges, all_idx, global_ranges


def quantize_variant_cached(
    fp32_onnx: Path,
    pre_onnx: Path,
    int8_onnx: Path,
    dataset,
    counts: dict[str, int],
    variant: str,
    seed: int,
    per_class_ranges: dict[int, dict[str, tuple[float, float]]],
    all_idx: list[int],
    global_ranges: dict[str, tuple[float, float]],
    gamma: float = 1.0,
) -> Path:
    if variant == "percentile_plain":
        calib_loader = make_calibration_loader(
            dataset, num_samples=128, batch_size=16, strategy="random", seed=seed, num_workers=0
        )
        return quantize_ort_static(fp32_onnx, int8_onnx, calib_loader, method="percentile", per_channel=True, percentile=99.9)

    if variant == "percentile_balanced":
        # PlantVillage (K=38): 3/class=114 images (divisible by batch_size=6) avoids ORT histogram OOM/inhomogeneous batch errors
        if len(classes) > 20:
            rng_pb = np.random.default_rng(seed)
            pb_idx = []
            for k in range(n_classes):
                c_idx = np.where(targets == k)[0]
                pb_idx.extend(rng_pb.choice(c_idx, size=min(3, len(c_idx)), replace=False).tolist())
            bal_loader = DataLoader(Subset(dataset, pb_idx), batch_size=6, shuffle=False, num_workers=0)
        else:
            bal_loader = DataLoader(Subset(dataset, all_idx), batch_size=8, shuffle=False, num_workers=0)
        return quantize_ort_static(fp32_onnx, int8_onnx, bal_loader, method="percentile", per_channel=True, percentile=99.9)

    sess = ort.InferenceSession(str(pre_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    del sess

    classes = dataset.classes
    total_n = sum(counts.values())
    n_classes = len(classes)
    raw_weights = {
        k: (total_n / (n_classes * max(1, counts[cls]))) ** gamma
        for k, cls in enumerate(classes)
    }
    w_sum = sum(raw_weights.values())
    weights = {k: v / w_sum for k, v in raw_weights.items()}

    minority_k = min(range(n_classes), key=lambda k: counts[classes[k]])
    overrides: dict[str, list[dict[str, np.float32]]] = {}

    for t_name in per_class_ranges[0].keys():
        if variant == "cw_no_guard":
            lo = sum(weights[k] * per_class_ranges[k][t_name][0] for k in range(n_classes) if t_name in per_class_ranges[k])
            hi = sum(weights[k] * per_class_ranges[k][t_name][1] for k in range(n_classes) if t_name in per_class_ranges[k])
        elif variant == "tail_guard_only":
            lo, hi = global_ranges.get(t_name, (0.0, 0.0))
            if t_name in per_class_ranges[minority_k]:
                m_lo, m_hi = per_class_ranges[minority_k][t_name]
                lo = min(lo, m_lo)
                hi = max(hi, m_hi)
        elif variant == "cw_pct":
            lo = sum(weights[k] * per_class_ranges[k][t_name][0] for k in range(n_classes) if t_name in per_class_ranges[k])
            hi = sum(weights[k] * per_class_ranges[k][t_name][1] for k in range(n_classes) if t_name in per_class_ranges[k])
            if t_name in per_class_ranges[minority_k]:
                m_lo, m_hi = per_class_ranges[minority_k][t_name]
                lo = min(lo, m_lo)
                hi = max(hi, m_hi)
        else:
            raise ValueError(variant)
        overrides[t_name] = [{"rmin": np.float32(lo), "rmax": np.float32(hi)}]

    calib_loader = DataLoader(Subset(dataset, all_idx), batch_size=8, shuffle=False, num_workers=0)
    quantize_static(
        model_input=str(pre_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=TorchCalibrationDataReader(calib_loader, input_name=input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        extra_options={"TensorQuantOverrides": overrides},
    )
    return int8_onnx


def resolve_fp32_onnx(ds_name: str, arch: str, sp: int, seed: int) -> Path | None:
    p = Path(f"results/onnx/{ds_name}_{arch}_taylor_s{sp}_seed{seed}_fp32.onnx")
    return p if p.exists() else None


def main() -> None:
    configs = [
        ("poultry_sterile", "data/poultry_sterile", "ncd", "efficientnet_b0", 30, [42, 123, 2026]),
        ("poultry_sterile", "data/poultry_sterile", "ncd", "mobilenetv2", 50, [42, 123, 2026]),
        ("appleleaf9", "data/appleleaf9", "grey_spot", "efficientnet_b0", 30, [42, 123, 2026]),
        ("appleleaf9", "data/appleleaf9", "grey_spot", "mobilenetv2", 50, [42, 123, 2026]),
        ("plantvillage", "data/plantvillage", "potato___healthy", "efficientnet_b0", 30, [42]),
        ("plantvillage", "data/plantvillage", "potato___healthy", "mobilenetv2", 50, [42]),
    ]
    variants = ["percentile_plain", "percentile_balanced", "cw_no_guard", "tail_guard_only", "cw_pct"]
    tracker = ExperimentTracker("calibration_component_ablation")
    results: list[dict] = []
    grouped: dict[tuple, list[dict]] = defaultdict(list)

    ds_cache: dict[str, dict] = {}
    for ds_name, root, minority, arch, sp, seeds in configs:
        if ds_name not in ds_cache:
            raw_ds = build_datasets(root)
            ds_cache[ds_name] = {
                "train_eval": raw_ds["train_eval"],
                "test": raw_ds["test"],
            }
            del raw_ds
            gc.collect()
        ds = ds_cache[ds_name]
        classes = ds["test"].classes
        counts = class_counts(ds["train_eval"])
        sorted_classes = sorted(classes, key=lambda c: counts[c])
        test_loader = DataLoader(ds["test"], batch_size=32, shuffle=False, num_workers=0)
        spc = 8 if ds_name == "plantvillage" else 16

        for seed in seeds:
            fp32_onnx = resolve_fp32_onnx(ds_name, arch, sp, seed)
            if fp32_onnx is None:
                print(f"[SKIP] Missing {ds_name} {arch} s{sp} seed{seed}")
                continue

            pre_onnx = Path(f"results/onnx/ablate_{ds_name}_{arch}_s{sp}_seed{seed}.pre.onnx")
            quant_pre_process(str(fp32_onnx), str(pre_onnx))
            per_class_ranges, all_idx, global_ranges = collect_per_class_ranges(
                pre_onnx, ds["train_eval"], seed=seed, samples_per_class=spc
            )

            for var in variants:
                int8_onnx = Path(f"results/onnx/ablate_{ds_name}_{arch}_s{sp}_seed{seed}_{var}.onnx")
                quantize_variant_cached(
                    fp32_onnx, pre_onnx, int8_onnx, ds["train_eval"], counts, var, seed,
                    per_class_ranges, all_idx, global_ranges,
                )
                m = evaluate_onnx_model(int8_onnx, test_loader, classes, minority)
                print(
                    f"[{ds_name:15s} | {arch:15s} | s{sp} | seed={seed} | {var:19s}] "
                    f"acc={m['accuracy']:.4f} bal={m['balanced_accuracy']:.4f} mf1={m['macro_f1']:.4f} "
                    f"min_rec={m['minority_recall']:.4f} worst={m['worst_class_recall']:.4f}"
                )
                with tracker.start_run(
                    run_name=f"{ds_name}_{arch}_s{sp}_seed{seed}_{var}",
                    params={
                        "dataset": ds_name, "arch": arch, "sparsity": sp / 100.0,
                        "seed": seed, "calib_variant": var, "samples_per_class": spc,
                    },
                    tags={"phase": "calibration_component_ablation"},
                ):
                    tracker.log_final_metrics({
                        "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                        "macro_f1": m["macro_f1"], "gmean": m["gmean"], "mcc": m["mcc"],
                        "minority_recall": m["minority_recall"], "worst_class_recall": m["worst_class_recall"],
                    })
                    # Log per-class recall & F1 sorted from rarest to most frequent class (curve in MLflow)
                    for rank, cls_name in enumerate(sorted_classes):
                        mlflow.log_metrics({
                            "class_recall_sorted": m["per_class_recall"][cls_name],
                            "class_f1_sorted": m["per_class_f1"][cls_name],
                            "class_train_count": float(counts[cls_name]),
                        }, step=rank)

                results.append({"dataset": ds_name, "arch": arch, "sparsity": sp / 100.0, "seed": seed, "variant": var, "int8": m})
                grouped[(ds_name, arch, sp, var)].append(m)
                if int8_onnx.exists():
                    int8_onnx.unlink()

            if pre_onnx.exists():
                pre_onnx.unlink()
            Path("results/calibration_component_ablation.json").write_text(json.dumps(results, indent=2))

    def fmt(vals: list[float]) -> str:
        return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}" if len(vals) > 1 else f"{vals[0]:.4f}"

    rows = []
    for (ds_name, arch, sp, var), items in sorted(grouped.items()):
        rows.append([
            ds_name, arch, f"0.{sp//10}", var, str(len(items)),
            fmt([x["accuracy"] for x in items]),
            fmt([x["balanced_accuracy"] for x in items]),
            fmt([x["macro_f1"] for x in items]),
            fmt([x["minority_recall"] for x in items]),
            fmt([x["worst_class_recall"] for x in items]),
        ])
    rep = tracker.write_markdown_report(
        filename_prefix="calibration_component_ablation",
        title="Calibration Component Ablation (Taylor-Pruned Models, All Datasets)",
        headers=["Dataset", "Arch", "Sparsity", "Variant", "Seeds", "Acc", "Bal-Acc", "Macro-F1", "Minority Rec", "Worst Rec"],
        rows=rows,
    )
    print(f"\nSaved Report: {rep}")


if __name__ == "__main__":
    main()
