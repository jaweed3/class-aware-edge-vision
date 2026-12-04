from __future__ import annotations

from pathlib import Path
from typing import Literal

import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader


class TorchCalibrationDataReader(CalibrationDataReader):
    """Wrap a PyTorch DataLoader for ONNX Runtime static calibration."""

    def __init__(self, loader: DataLoader, input_name: str = "input") -> None:
        self.input_name = input_name
        self._batches = [{input_name: x.numpy()} for x, _ in loader]
        self._idx = 0

    def get_next(self) -> dict | None:
        if self._idx >= len(self._batches):
            return None
        batch = self._batches[self._idx]
        self._idx += 1
        return batch

    def rewind(self) -> None:
        self._idx = 0


def export_onnx(
    model: torch.nn.Module,
    out_path: str | Path,
    img_size: int = 224,
    opset: int = 17,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(out_path),
        opset_version=opset,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    return out_path


_CALIB_METHOD_MAP = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
    "distribution": CalibrationMethod.Distribution,
}


def quantize_ort_static(
    fp32_onnx: str | Path,
    int8_onnx: str | Path,
    calib_loader: DataLoader,
    method: Literal["minmax", "entropy", "percentile", "distribution"] = "minmax",
    per_channel: bool = True,
    percentile: float = 99.9,
    quant_format: Literal["QDQ", "QOperator"] = "QDQ",
) -> Path:
    fp32_onnx = Path(fp32_onnx)
    int8_onnx = Path(int8_onnx)
    int8_onnx.parent.mkdir(parents=True, exist_ok=True)

    pre_onnx = int8_onnx.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_onnx), str(pre_onnx))

    sess = ort.InferenceSession(str(pre_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = TorchCalibrationDataReader(calib_loader, input_name=input_name)

    extra_options: dict = {}
    if method == "percentile":
        extra_options["CalibPercentile"] = float(percentile)

    q_fmt = QuantFormat.QDQ if quant_format == "QDQ" else QuantFormat.QOperator
    quantize_static(
        model_input=str(pre_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=reader,
        quant_format=q_fmt,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=_CALIB_METHOD_MAP[method],
        extra_options=extra_options,
    )
    if pre_onnx.exists():
        pre_onnx.unlink()
    return int8_onnx
