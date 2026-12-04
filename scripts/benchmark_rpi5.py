from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def read_governor() -> str:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return p.read_text().strip() if p.exists() else "unknown"


def inspect_ort_fusion(onnx_path: Path, threads: int) -> dict[str, int]:
    """Run ORT graph optimization and count fused QLinearConv / Q / DQ / Conv nodes."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
        opt_path = tmp.name
    opts.optimized_model_filepath = opt_path

    try:
        ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        m = onnx.load(opt_path)
        counts: dict[str, int] = {}
        for node in m.graph.node:
            counts[node.op_type] = counts.get(node.op_type, 0) + 1
        return {
            "total_nodes": len(m.graph.node),
            "QLinearConv": counts.get("QLinearConv", 0),
            "ConvInteger": counts.get("ConvInteger", 0),
            "Conv": counts.get("Conv", 0),
            "QuantizeLinear": counts.get("QuantizeLinear", 0),
            "DequantizeLinear": counts.get("DequantizeLinear", 0),
        }
    finally:
        if os.path.exists(opt_path):
            os.remove(opt_path)


def benchmark_model(
    onnx_path: Path,
    threads: int,
    warmup: int = 15,
    runs: int = 100,
    img_size: int = 224,
) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: x})

    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / mean_ms, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", default="onnx_fase4")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--cooldown", type=float, default=0.5)
    parser.add_argument("--out-json", default="results/fase4_rpi5_benchmark.json")
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args()

    onnx_files = sorted(
        f for f in Path(args.onnx_dir).glob("*.onnx")
        if not any(ex in f.stem for ex in args.exclude)
    )
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {args.onnx_dir}")

    gov = read_governor()
    host = platform.node()
    arch = platform.machine()
    ort_ver = ort.__version__
    print(f"Host={host} ({arch}) | Governor={gov} | ORT={ort_ver} | Models={len(onnx_files)}")

    results: list[dict] = []
    md_rows: list[list[str]] = []

    for f in onnx_files:
        size_mb = round(f.stat().st_size / (1024 * 1024), 3)
        fusion = inspect_ort_fusion(f, threads=args.threads[-1])
        row_entry: dict = {
            "model": f.stem,
            "file": f.name,
            "size_mb": size_mb,
            "fusion": fusion,
            "threads": {},
        }
        for t in args.threads:
            m = benchmark_model(f, threads=t, warmup=args.warmup, runs=args.runs)
            row_entry["threads"][str(t)] = m
            print(
                f"  [{f.stem:55s} | {t}T] "
                f"mean={m['mean_ms']:6.2f}ms (p95={m['p95_ms']:6.2f}ms) | "
                f"FPS={m['fps']:6.2f} | QLinearConv={fusion['QLinearConv']}"
            )

        t1 = row_entry["threads"].get("1", {})
        t4 = row_entry["threads"].get("4", {})
        md_rows.append([
            f.stem,
            f"{size_mb:.2f} MB",
            str(fusion["QLinearConv"]),
            str(fusion["Conv"]),
            f"{t1.get('mean_ms', '-')} ms",
            f"{t4.get('mean_ms', '-')} ms",
            f"{t4.get('fps', '-')}",
            f"{t4.get('peak_rss_mb', '-')} MB",
        ])
        results.append(row_entry)
        if args.cooldown > 0:
            time.sleep(args.cooldown)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now().isoformat(),
        "host": host,
        "arch": arch,
        "governor": gov,
        "onnxruntime": ort_ver,
        "warmup": args.warmup,
        "runs": args.runs,
        "results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2))

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_md = Path(args.out_md or f"reports/fase4_rpi5_benchmark_{ts}.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    headers = ["Model", "Size", "QLinearConv", "Conv", "1T Latency", "4T Latency", "4T FPS", "Peak RSS"]
    lines = [
        "# Fase 4: Raspberry Pi 5 Hardware Profiling",
        "",
        f"- **Host:** `{host}` (`{arch}`) | **Governor:** `{gov}` | **ORT:** `{ort_ver}`",
        f"- **Protocol:** {args.warmup} warmup + {args.runs} timed runs, `batch=1`, `CPUExecutionProvider`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(r) + " |" for r in md_rows],
    ]
    out_md.write_text("\n".join(lines) + "\n")
    print(f"\nSaved JSON: {out_json}\nSaved MD: {out_md}")


if __name__ == "__main__":
    main()
