from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from datasets import load_dataset
from PIL import Image
from sklearn.model_selection import train_test_split


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash for fast near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def sanitize_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip()).strip("_").lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir or f"data/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.hf_id}...")
    ds = load_dataset(args.hf_id, split="train")
    label_names = ds.features["label"].names
    clean_names = [sanitize_name(n) for n in label_names]

    # Exact SHA256 + 64-bit dHash deduplication
    seen_sha: set[str] = set()
    seen_dhash: set[int] = set()
    kept_indices: list[int] = []
    kept_labels: list[int] = []
    dup_sha = 0
    dup_dhash = 0

    for idx in range(len(ds)):
        item = ds[idx]
        img: Image.Image = item["image"].convert("RGB")
        sha = hashlib.sha256(img.tobytes()).hexdigest()
        if sha in seen_sha:
            dup_sha += 1
            continue
        dh = compute_dhash(img)
        if dh in seen_dhash:
            dup_dhash += 1
            continue
        seen_sha.add(sha)
        seen_dhash.add(dh)
        kept_indices.append(idx)
        kept_labels.append(int(item["label"]))

    print(f"Total raw: {len(ds)} | Exact dups removed: {dup_sha} | dHash dups removed: {dup_dhash} | Sterile: {len(kept_indices)}")

    # Stratified 70 / 15 / 15 split
    idx_train, idx_tmp, y_train, y_tmp = train_test_split(
        kept_indices, kept_labels, test_size=0.30, stratify=kept_labels, random_state=args.seed
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=args.seed
    )

    splits = {"train": idx_train, "val": idx_val, "test": idx_test}
    split_counts: dict[str, dict[str, int]] = {}

    for split_name, indices in splits.items():
        counts = Counter()
        for i, ds_idx in enumerate(indices):
            item = ds[ds_idx]
            cls_name = clean_names[int(item["label"])]
            cls_dir = out_dir / split_name / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            img = item["image"].convert("RGB")
            img.save(cls_dir / f"{ds_idx:06d}.jpg", quality=95)
            counts[cls_name] += 1
        split_counts[split_name] = dict(sorted(counts.items()))

    train_counts = split_counts["train"]
    minority_cls = min(train_counts, key=train_counts.get)
    majority_cls = max(train_counts, key=train_counts.get)
    ir = train_counts[majority_cls] / max(1, train_counts[minority_cls])

    audit = {
        "hf_id": args.hf_id,
        "name": args.name,
        "raw_total": len(ds),
        "exact_dups_removed": dup_sha,
        "dhash_dups_removed": dup_dhash,
        "sterile_total": len(kept_indices),
        "num_classes": len(clean_names),
        "classes": sorted(clean_names),
        "minority_class": minority_cls,
        "majority_class": majority_cls,
        "imbalance_ratio": round(ir, 2),
        "splits": split_counts,
        "seed": args.seed,
    }
    Path(f"results/{args.name}_audit.json").write_text(json.dumps(audit, indent=2))

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    md_lines = [
        f"# Dataset Audit: {args.name} (`{args.hf_id}`)",
        "",
        f"- **Timestamp:** `{ts}`",
        f"- **Raw total:** {len(ds)} | **Exact dups removed:** {dup_sha} | **dHash dups removed:** {dup_dhash} | **Sterile total:** {len(kept_indices)}",
        f"- **Classes ({len(clean_names)}):** {', '.join(sorted(clean_names))}",
        f"- **Minority class:** `{minority_cls}` ({train_counts[minority_cls]} train) | **Majority:** `{majority_cls}` ({train_counts[majority_cls]} train) | **IR:** `{ir:.2f}x`",
        "",
        "| Class | Train | Val | Test | Total |",
        "| --- | :---: | :---: | :---: | :---: |",
    ]
    for c in sorted(clean_names):
        tr = split_counts["train"].get(c, 0)
        va = split_counts["val"].get(c, 0)
        te = split_counts["test"].get(c, 0)
        md_lines.append(f"| {c} | {tr} | {va} | {te} | {tr+va+te} |")
    Path(f"reports/{args.name}_audit_{ts}.md").write_text("\n".join(md_lines) + "\n")

    print(f"Saved sterile dataset to {out_dir}")
    print(f"Minority class: {minority_cls} ({train_counts[minority_cls]}) | Majority: {majority_cls} ({train_counts[majority_cls]}) | IR={ir:.2f}x")


if __name__ == "__main__":
    main()
