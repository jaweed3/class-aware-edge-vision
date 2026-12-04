from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    rpi_path = Path("results/fase4_rpi5_benchmark.json")
    if not rpi_path.exists():
        raise FileNotFoundError("Run benchmark_rpi5.py first and copy results/fase4_rpi5_benchmark.json")

    rpi = {r["model"]: r for r in json.loads(rpi_path.read_text())["results"]}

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
                "is_cw": "cw_mse" in name,
                "is_mn2": "mobilenetv2" in name,
                "is_poultry": name.startswith("poultry_sterile"),
            })

    if not points:
        print("No matching points found.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, metric, ylabel in [
        (axes[0], "min_rec", "Minority-Class Recall (%)"),
        (axes[1], "macro_f1", "Macro-F1 (%)"),
    ]:
        for pt in points:
            color = "#1f77b4" if pt["is_cw"] else "#d62728"
            marker = "o" if pt["is_poultry"] else "^"
            ax.scatter(
                pt["lat_ms"],
                pt[metric],
                c=color,
                marker=marker,
                s=95,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.6,
            )

        # Clean custom legend without cluttered overlapping text
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], marker="o", color="w", label="Poultry (Ours: cw_pct)", markerfacecolor="#1f77b4", markeredgecolor="k", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Poultry (MinMax)", markerfacecolor="#d62728", markeredgecolor="k", markersize=8),
            Line2D([0], [0], marker="^", color="w", label="AppleLeaf9 (Ours: cw_pct)", markerfacecolor="#1f77b4", markeredgecolor="k", markersize=8),
            Line2D([0], [0], marker="^", color="w", label="AppleLeaf9 (MinMax)", markerfacecolor="#d62728", markeredgecolor="k", markersize=8),
        ]
        ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
        ax.axvspan(3.5, 7.2, color="#e8f4f8", alpha=0.35, zorder=0)
        ax.text(5.35, 71.0, "MNV2\n(s=0.5)", ha="center", fontsize=8, color="#333333")
        ax.axvspan(14.0, 19.5, color="#f5f0e8", alpha=0.35, zorder=0)
        ax.text(16.75, 71.0, "EB0\n(s=0.3)", ha="center", fontsize=8, color="#333333")
        ax.set_ylim(68, 100)
        ax.set_xlabel("Raspberry Pi 5 4-Thread Latency (ms)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Pareto Frontier: Raspberry Pi 5 Latency vs. Imbalanced Performance (INT8 QDQ)", fontweight="bold")
    fig.tight_layout()
    out_fig = Path("reports/fase4_pareto_rpi5.png")
    fig.savefig(out_fig, dpi=220)
    Path("paper/figures/fase4_pareto_rpi5.png").write_bytes(out_fig.read_bytes())
    print(f"Saved clean {out_fig}")


if __name__ == "__main__":
    main()
PY