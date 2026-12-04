from __future__ import annotations

import json
from pathlib import Path

from src.utils.tracker import ExperimentTracker


def load_accuracy_map() -> dict[str, dict]:
    acc_map: dict[str, dict] = {}
    for jf, prefix in [
        ("results/fase2_ablation_mn2.json", "poultry_sterile"),
        ("results/fase2_ablation_eb0_s30.json", "poultry_sterile"),
        ("results/fase3_appleleaf9_mn2_s50.json", "appleleaf9"),
        ("results/fase3_appleleaf9_eb0_s30.json", "appleleaf9"),
    ]:
        p = Path(jf)
        if not p.exists():
            continue
        for item in json.loads(p.read_text()):
            sp = int(round(item["sparsity"] * 100))
            seed = item.get("seed", 42)
            base = f"{prefix}_{item['arch']}_{item['prune_method']}_s{sp}_seed{seed}"
            acc_map[f"{base}_fp32"] = item["fp32"]
            acc_map[f"{base}_{item['calib']}_int8"] = item["int8"]
    return acc_map


def main() -> None:
    rpi_path = Path("results/fase4_rpi5_benchmark.json")
    payload = json.loads(rpi_path.read_text())
    acc_map = load_accuracy_map()
    tracker = ExperimentTracker("fase4_rpi5_hardware")

    md_files = sorted(Path("reports").glob("fase4_rpi5_benchmark_*.md"))
    pareto_png = Path("reports/fase4_pareto_rpi5.png")
    shared_artifacts = [p for p in [pareto_png, rpi_path, *(md_files[-1:] if md_files else [])] if p.exists()]

    for idx, r in enumerate(payload["results"]):
        t1 = r["threads"].get("1", {})
        t4 = r["threads"].get("4", {})
        model_name = r["model"]
        precision = "int8_qdq" if "int8" in model_name else "fp32"
        dataset = "appleleaf9" if model_name.startswith("appleleaf9") else ("poultry_sterile" if model_name.startswith("poultry_sterile") else "poultry_unpruned")

        metrics: dict[str, float] = {
            "size_mb": r["size_mb"],
            "qlinearconv_nodes": r["fusion"]["QLinearConv"],
            "conv_nodes": r["fusion"]["Conv"],
            "quantize_linear_nodes": r["fusion"]["QuantizeLinear"],
            "dequantize_linear_nodes": r["fusion"]["DequantizeLinear"],
            "total_nodes": r["fusion"]["total_nodes"],
            "latency_1t_ms": t1.get("mean_ms", 0.0),
            "median_1t_ms": t1.get("median_ms", 0.0),
            "p95_1t_ms": t1.get("p95_ms", 0.0),
            "fps_1t": t1.get("fps", 0.0),
            "latency_4t_ms": t4.get("mean_ms", 0.0),
            "median_4t_ms": t4.get("median_ms", 0.0),
            "p95_4t_ms": t4.get("p95_ms", 0.0),
            "fps_4t": t4.get("fps", 0.0),
            "peak_rss_mb": t4.get("peak_rss_mb", 0.0),
        }
        if model_name in acc_map:
            am = acc_map[model_name]
            metrics.update({
                "test_accuracy": am["accuracy"],
                "test_macro_f1": am["macro_f1"],
                "test_minority_recall": am["minority_recall"],
                "test_balanced_accuracy": am.get("balanced_accuracy", am["macro_f1"]),
            })

        tracker.log_run(
            run_name=model_name,
            params={
                "model": model_name,
                "dataset": dataset,
                "precision": precision,
                "host": payload["host"],
                "arch": payload["arch"],
                "governor": payload["governor"],
                "onnxruntime": payload["onnxruntime"],
            },
            metrics=metrics,
            artifacts=shared_artifacts if idx == 0 else None,
            tags={"phase": "fase4_rpi5_hardware"},
        )
    print(f"Logged {len(payload['results'])} RPi 5 benchmark runs to MLflow.")


if __name__ == "__main__":
    main()
