from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


FILES = [
    ("poultry_sterile", "results/fase2_ablation_mn2.json", "seed42"),
    ("poultry_sterile", "results/fase3_poultry_mn2_s50_multiseed.json", "multiseed"),
    ("poultry_sterile", "results/fase2_ablation_eb0_s30.json", "seed42"),
    ("poultry_sterile", "results/fase3_poultry_eb0_s30_multiseed.json", "multiseed"),
    ("appleleaf9", "results/fase3_appleleaf9_mn2_s50.json", "seed42"),
    ("appleleaf9", "results/fase3_appleleaf9_mn2_s50_multiseed.json", "multiseed"),
    ("appleleaf9", "results/fase3_appleleaf9_eb0_s30.json", "seed42"),
    ("appleleaf9", "results/fase3_appleleaf9_eb0_s30_multiseed.json", "multiseed"),
    ("plantvillage", "results/fase3_plantvillage_mn2_s50.json", "seed42"),
    ("plantvillage", "results/fase3_plantvillage_eb0_s30.json", "seed42"),
]


def fmt(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}"


def main() -> None:
    grouped: dict[tuple, list[dict]] = defaultdict(list)

    for default_ds, fpath, _ in FILES:
        p = Path(fpath)
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        for r in rows:
            ds = r.get("dataset", default_ds)
            key = (ds, r["arch"], float(r["sparsity"]), r["prune_method"], r["calib"])
            grouped[key].append(r["int8"])

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lines = [
        "# Fase 3 Multi-Dataset & Multi-Seed Summary Report",
        "",
        f"- **Generated:** `{ts}`",
        "- **Datasets:** `poultry_sterile` (4 cls, IR=3.79x), `appleleaf9` (9 cls, IR=16.11x), `plantvillage` (38 cls, IR=36.28x)",
        "",
        "| Dataset | Arch | Sparsity | Pruning | Calib | Seeds (n) | Acc | Bal-Acc | Macro-F1 | G-Mean | Minority Rec | Worst-Class Rec |",
        "| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key in sorted(grouped.keys()):
        ds, arch, sp, pm, cal = key
        items = grouped[key]
        accs = [x["accuracy"] for x in items]
        bals = [x.get("balanced_accuracy", np.mean(list(x["per_class_recall"].values()))) for x in items]
        f1s = [x["macro_f1"] for x in items]
        gms = [
            x.get("gmean", float(np.prod(list(x["per_class_recall"].values())) ** (1.0 / len(x["per_class_recall"]))))
            for x in items
        ]
        mrecs = [x["minority_recall"] for x in items]
        wrecs = [x.get("worst_class_recall", min(x["per_class_recall"].values())) for x in items]
        lines.append(
            f"| {ds} | {arch} | {sp:.1f} | {pm} | {cal} | {len(items)} | "
            f"{fmt(accs)} | {fmt(bals)} | {fmt(f1s)} | {fmt(gms)} | {fmt(mrecs)} | {fmt(wrecs)} |"
        )

    out_path = Path("reports/FASE3_FINAL_SUMMARY.md")
    out_path.write_text("\n".join(lines) + "\n")
    print(out_path.read_text())


if __name__ == "__main__":
    main()
