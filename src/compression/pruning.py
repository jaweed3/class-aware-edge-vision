from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch_pruning as tp
from torch.utils.data import DataLoader


def get_ignored_layers(model: nn.Module, arch: str) -> list[nn.Module]:
    """Protect final classification head from structural pruning."""
    if arch in ("mobilenetv2", "efficientnet_b0"):
        return [model.classifier]
    if hasattr(model, "head"):
        return [model.head]
    if hasattr(model, "fc"):
        return [model.fc]
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return [linears[-1]] if linears else []


def _accumulate_taylor_grads(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 8,
) -> None:
    model.train()
    model.zero_grad()
    criterion = nn.CrossEntropyLoss()
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = criterion(model(x), y)
        loss.backward()


def _accumulate_minimax_grads(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
    max_batches: int = 16,
) -> dict[nn.Parameter, torch.Tensor]:
    """Compute per-parameter worst-class Taylor saliency: max_k |w * dL_k/dw|."""
    # Freeze BatchNorm running stats so single-class slices do not corrupt BN before fine-tuning
    model.eval()
    criterion = nn.CrossEntropyLoss()
    max_sal: dict[nn.Parameter, torch.Tensor] = {
        p: torch.zeros_like(p.data) for p in model.parameters() if p.requires_grad
    }

    xs, ys = [], []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        xs.append(x)
        ys.append(y)
    all_x = torch.cat(xs, dim=0)
    all_y = torch.cat(ys, dim=0)

    for k in range(num_classes):
        mask = all_y == k
        if not mask.any():
            continue
        xk = all_x[mask].to(device, non_blocking=True)
        yk = all_y[mask].to(device, non_blocking=True)
        model.zero_grad()
        loss_k = criterion(model(xk), yk)
        loss_k.backward()
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                sal_k = (p.data * p.grad).abs()
                max_sal[p] = torch.maximum(max_sal[p], sal_k)

    model.zero_grad()
    return max_sal


class MinimaxTaylorImportance(tp.importance.GroupTaylorImportance):
    """Group Taylor importance using worst-class saliency: max_k |W * dL_k/dW|."""

    def __init__(self, minimax_sal: dict[nn.Parameter, torch.Tensor]) -> None:
        super().__init__(group_reduction="mean", normalizer="mean")
        self.minimax_sal = minimax_sal

    @torch.no_grad()
    def __call__(self, group: tp.dependency.Group) -> torch.Tensor:
        saved_grads: list[tuple[nn.Parameter, torch.Tensor | None]] = []
        for dep, _ in group:
            layer = dep.target.module
            for p in layer.parameters():
                if p in self.minimax_sal:
                    saved_grads.append((p, p.grad))
                    sign = torch.where(p.data >= 0, 1.0, -1.0)
                    denom = p.data.abs().clamp(min=1e-12) * sign
                    p.grad = self.minimax_sal[p] / denom
        try:
            imp = super().__call__(group)
        finally:
            for p, g in saved_grads:
                p.grad = g
        return imp


def prune_model_depgraph(
    model: nn.Module,
    arch: str,
    method: Literal["l1", "l2", "taylor", "minimax_taylor"],
    sparsity: float,
    grad_loader: DataLoader | None = None,
    num_classes: int = 4,
    img_size: int = 224,
    device: str | torch.device = "cuda",
) -> nn.Module:
    """Apply DepGraph structured channel pruning."""
    device = torch.device(device)
    model = model.to(device)
    example_inputs = torch.randn(1, 3, img_size, img_size, device=device)
    ignored_layers = get_ignored_layers(model, arch)

    if method == "l1":
        imp = tp.importance.GroupMagnitudeImportance(p=1)
    elif method == "l2":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
    elif method == "taylor":
        assert grad_loader is not None, "grad_loader required for taylor pruning"
        _accumulate_taylor_grads(model, grad_loader, device)
        imp = tp.importance.GroupTaylorImportance()
    elif method == "minimax_taylor":
        assert grad_loader is not None, "grad_loader required for minimax_taylor pruning"
        sal = _accumulate_minimax_grads(model, grad_loader, num_classes, device)
        imp = MinimaxTaylorImportance(sal)
    else:
        raise ValueError(f"Unknown pruning method: {method}")

    pruner = tp.pruner.BasePruner(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=1,
        pruning_ratio=sparsity,
        global_pruning=True,
        ignored_layers=ignored_layers,
    )
    pruner.step()
    model.zero_grad()
    return model
