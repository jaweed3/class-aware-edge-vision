from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


class CachedImageDataset(Dataset):
    """Pre-resizes images to uint8 (3, H, W) tensors and caches to .pt on disk for <1s startup."""

    def __init__(
        self,
        root: str | Path,
        img_size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        augment: bool = False,
        cache_dir: str | Path = "data/.cache",
    ) -> None:
        root = Path(root)
        self.augment = augment
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.aug_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ]) if augment else None

        cache_path = Path(cache_dir) / f"{root.parent.name}_{root.name}_{img_size}.pt"
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            self.classes = payload["classes"]
            self.targets = payload["targets"]
            self.images = payload["images"]
            return

        folder = datasets.ImageFolder(str(root))
        self.classes = folder.classes
        self.targets = folder.targets
        resize_tf = transforms.Resize((img_size, img_size))
        n = len(folder.samples)
        self.images = torch.empty((n, 3, img_size, img_size), dtype=torch.uint8)
        for i, (path, _) in enumerate(folder.samples):
            with Image.open(path) as img:
                img = resize_tf(img.convert("RGB"))
                arr = np.asarray(img, dtype=np.uint8).copy()
                self.images[i] = torch.from_numpy(arr).permute(2, 0, 1)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"classes": self.classes, "targets": self.targets, "images": self.images}, cache_path)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        x = self.images[idx]
        if self.aug_tf is not None:
            x = self.aug_tf(x)
        x = x.float().div_(255.0)
        x = (x - self.mean) / self.std
        return x, self.targets[idx]


def build_datasets(
    root: str | Path,
    img_size: int = 224,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> dict[str, CachedImageDataset]:
    root = Path(root)
    train_eval = CachedImageDataset(root / "train", img_size, mean, std, augment=False)
    train = CachedImageDataset.__new__(CachedImageDataset)
    train.classes = train_eval.classes
    train.targets = train_eval.targets
    train.images = train_eval.images
    train.mean = train_eval.mean
    train.std = train_eval.std
    train.augment = True
    train.aug_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
    ])
    return {
        "train": train,
        "train_eval": train_eval,
        "val": CachedImageDataset(root / "val", img_size, mean, std, augment=False),
        "test": CachedImageDataset(root / "test", img_size, mean, std, augment=False),
    }


def make_calibration_loader(
    dataset: CachedImageDataset,
    num_samples: int = 256,
    batch_size: int = 32,
    strategy: Literal["random", "balanced"] = "random",
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    n_classes = len(dataset.classes)

    if strategy == "random":
        idx = rng.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    elif strategy == "balanced":
        per_class = max(1, num_samples // n_classes)
        chosen = []
        for c in range(n_classes):
            c_idx = np.where(targets == c)[0]
            take = min(per_class, len(c_idx))
            chosen.append(rng.choice(c_idx, size=take, replace=False))
        idx = np.concatenate(chosen)
    else:
        raise ValueError(f"Unknown calibration strategy: {strategy}")

    subset = Subset(dataset, idx.tolist())
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


def class_counts(dataset: CachedImageDataset) -> dict[str, int]:
    targets = np.array(dataset.targets)
    return {cls: int((targets == i).sum()) for i, cls in enumerate(dataset.classes)}
