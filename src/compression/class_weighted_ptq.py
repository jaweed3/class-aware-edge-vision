from __future__ import annotations

from pathlib import Path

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

from src.compression.ptq import TorchCalibrationDataReader


def compute_class_weighted_overrides(
    pre_onnx: Path,
    dataset,
    class_counts: dict[str, int],
    gamma: float = 1.0,
    percentile: float = 99.9,
    samples_per_class: int = 16,
    batch_size: int = 8,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, np.float32]]], list[int]]:
    """Compute per-class ORT Percentile ranges and blend with inverse-frequency weights."""
    sess = ort.InferenceSession(str(pre_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    del sess

    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    classes = dataset.classes
    total_n = sum(class_counts.values())
    n_classes = len(classes)

    raw_weights = {
        k: (total_n / (n_classes * max(1, class_counts[cls]))) ** gamma
        for k, cls in enumerate(classes)
    }
    w_sum = sum(raw_weights.values())
    weights = {k: v / w_sum for k, v in raw_weights.items()}

    per_class_ranges: dict[int, dict[str, tuple[float, float]]] = {}
    all_calib_indices: list[int] = []

    for k in range(n_classes):
        c_idx = np.where(targets == k)[0]
        take = min(samples_per_class, len(c_idx))
        chosen = rng.choice(c_idx, size=take, replace=False).tolist()
        all_calib_indices.extend(chosen)

        loader_k = DataLoader(Subset(dataset, chosen), batch_size=batch_size, shuffle=False, num_workers=0)
        reader_k = TorchCalibrationDataReader(loader_k, input_name=input_name)
        calibrator = create_calibrator(
            str(pre_onnx),
            None,
            calibrate_method=CalibrationMethod.Percentile,
            extra_options={"num_bins": 2048, "percentile": float(percentile)},
        )
        calibrator.collect_data(reader_k)
        td = calibrator.compute_data().data
        per_class_ranges[k] = {t: (float(v.lowest), float(v.highest)) for t, v in td.items()}

    overrides: dict[str, list[dict[str, np.float32]]] = {}
    tensor_names = list(per_class_ranges[0].keys())
    minority_k = min(range(n_classes), key=lambda k: class_counts[classes[k]])

    for t_name in tensor_names:
        lo_cw = sum(weights[k] * per_class_ranges[k][t_name][0] for k in range(n_classes) if t_name in per_class_ranges[k])
        hi_cw = sum(weights[k] * per_class_ranges[k][t_name][1] for k in range(n_classes) if t_name in per_class_ranges[k])
        # Protect minority class tails from being clipped below their own 99.9th percentile
        if t_name in per_class_ranges[minority_k]:
            m_lo, m_hi = per_class_ranges[minority_k][t_name]
            lo_cw = min(lo_cw, m_lo)
            hi_cw = max(hi_cw, m_hi)
        overrides[t_name] = [{"rmin": np.float32(lo_cw), "rmax": np.float32(hi_cw)}]

    return overrides, all_calib_indices


def quantize_class_weighted_static(
    fp32_onnx: str | Path,
    int8_onnx: str | Path,
    dataset,
    class_counts: dict[str, int],
    gamma: float = 1.0,
    samples_per_class: int = 16,
    batch_size: int = 8,
    per_channel: bool = True,
    seed: int = 42,
) -> Path:
    fp32_onnx = Path(fp32_onnx)
    int8_onnx = Path(int8_onnx)
    int8_onnx.parent.mkdir(parents=True, exist_ok=True)

    pre_onnx = int8_onnx.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_onnx), str(pre_onnx))

    overrides, calib_indices = compute_class_weighted_overrides(
        pre_onnx=pre_onnx,
        dataset=dataset,
        class_counts=class_counts,
        gamma=gamma,
        samples_per_class=samples_per_class,
        batch_size=batch_size,
        seed=seed,
    )

    sess = ort.InferenceSession(str(pre_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    del sess

    calib_loader = DataLoader(Subset(dataset, calib_indices), batch_size=batch_size, shuffle=False, num_workers=0)
    reader = TorchCalibrationDataReader(calib_loader, input_name=input_name)

    quantize_static(
        model_input=str(pre_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        extra_options={"TensorQuantOverrides": overrides},
    )
    if pre_onnx.exists():
        pre_onnx.unlink()
    return int8_onnx
