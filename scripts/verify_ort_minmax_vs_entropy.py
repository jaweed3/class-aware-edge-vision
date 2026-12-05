from __future__ import annotations

import json
from pathlib import Path

import onnx
import onnxruntime as ort

from src.compression.ptq import quantize_ort_static
from src.data.poultry import build_datasets, make_calibration_loader


def main() -> None:
    ds = build_datasets("data/poultry_sterile")
    fp32 = Path("results/onnx/poultry_sterile_efficientnet_b0_taylor_s30_seed42_fp32.onnx")
    if not fp32.exists():
        raise FileNotFoundError(f"Missing FP32 model: {fp32}")

    p_mm = Path("/tmp/verify_mm.onnx")
    p_ent = Path("/tmp/verify_ent.onnx")

    loader_mm = make_calibration_loader(ds["train_eval"], num_samples=64, batch_size=16, strategy="random", seed=42)
    quantize_ort_static(fp32, p_mm, loader_mm, method="minmax", per_channel=True)

    loader_ent = make_calibration_loader(ds["train_eval"], num_samples=64, batch_size=16, strategy="random", seed=42)
    quantize_ort_static(fp32, p_ent, loader_ent, method="entropy", per_channel=True)

    m_mm = onnx.load(str(p_mm))
    m_ent = onnx.load(str(p_ent))
    s_mm = {i.name: onnx.numpy_helper.to_array(i).tolist() for i in m_mm.graph.initializer if "scale" in i.name}
    s_ent = {i.name: onnx.numpy_helper.to_array(i).tolist() for i in m_ent.graph.initializer if "scale" in i.name}
    differing = [k for k in s_mm if s_mm[k] != s_ent.get(k)]

    out = {
        "onnxruntime_version": ort.__version__,
        "model": str(fp32),
        "num_calib_samples": 64,
        "total_scale_initializers": len(s_mm),
        "differing_scale_initializers": len(differing),
    }
    Path("results/ort_minmax_vs_entropy_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    p_mm.unlink(missing_ok=True)
    p_ent.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
