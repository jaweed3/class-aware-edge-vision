from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    rpi_path = Path("results/fase4_rpi5_benchmark.json")
    if not rpi_path.exists():
        raise FileNotFoundError("Run benchmark_rpi5.py first and copy results/fase4_rpi5_benchmark.json")

    rpi = {r["model"]: r for r in json.loads(rpi_path.read_text())["results"]}

    # Load accuracy/minority recall from Fase 2 & Fase 3 seed=42 JSONs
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
            key = f"{prefix}_{item['arch']}_{item['prune_method']}_s{sp}_seed{seed}_{item['calib']}_int8"
            acc_map[key] = item["int8"]

    points = []
    for name, hw in rpi.items():
        if name in acc_map and "4" in hw["threads"]:
            points.append({
                "name": name,
                "lat_ms": hw["threads"]["4"]["mean_ms"],
                "min_rec": acc_map[name]["minority_recall"] * 100.0,
                "macro_f1": acc_map[name]["macro_f1"] * 100.0,
                "is_ours": ("cw_mse" in name or "minimax" in name),
            })

    if not points:
        print("No matching points found between RPi5 JSON and accuracy JSONs.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, ylabel in [
        (axes[0], "min_rec", "Minority-Class Recall (%)"),
        (axes[1], "macro_f1", "Macro-F1 (%)"),
    ]:
        for pt in points:
            color = "#1f77b4" if pt["is_ours"] else "#d62728"
            marker = "o" if pt["is_ours"] else "X"
            ax.scatter(pt["lat_ms"], pt[metric], c=color, marker=marker, s=90, alpha=0.85)
            short = pt["name"].replace("poultry_sterile_", "P:").replace("appleleaf9_", "A:")
            short = short.replace("mobilenetv2", "MN2").replace("efficientnet_b0", "EB0")
            short = short.replace("_seed42", "").replace("_int8", "")
            ax.annotate(short, (pt["lat_ms"], pt[metric]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Raspberry Pi 5 4-Thread Latency (ms)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Pareto Frontier: RPi 5 Latency vs Imbalanced Edge Performance (INT8)")
    fig.tight_layout()
    out_fig = Path("reports/fase4_pareto_rpi5.png")
    fig.savefig(out_fig, dpi=200)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
