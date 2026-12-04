from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.poultry import build_datasets
from src.eval.metrics import evaluate_torch_model
from src.models.factory import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/poultry.yaml")
    parser.add_argument("--arch", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = build_datasets(
        cfg["dataset"]["root"],
        img_size=cfg["dataset"]["img_size"],
        mean=tuple(cfg["dataset"]["normalize"]["mean"]),
        std=tuple(cfg["dataset"]["normalize"]["std"]),
    )
    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(ds["val"], batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(ds["test"], batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    classes = ds["train"].classes
    minority = cfg["dataset"]["minority_class"]

    model = build_model(args.arch, num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_ckpt = Path(f"checkpoints/poultry_fp32/{args.arch}_sterile.pth")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        scheduler.step()

        val_metrics = evaluate_torch_model(model, val_loader, classes, minority, device)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), out_ckpt)
        if epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[{args.arch}] Epoch {epoch:02d}/{args.epochs} | "
                f"loss={total_loss/len(ds['train']):.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
                f"val_{minority}_rec={val_metrics['minority_recall']:.4f}"
            )

    model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=False))
    test_metrics = evaluate_torch_model(model, test_loader, classes, minority, device)
    print(f"[{args.arch}] TEST: acc={test_metrics['accuracy']:.4f}, macro_f1={test_metrics['macro_f1']:.4f}, {minority}_rec={test_metrics['minority_recall']:.4f}")
    Path(f"results/{args.arch}_fp32_test.json").write_text(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
