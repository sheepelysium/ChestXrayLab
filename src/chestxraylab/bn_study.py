"""比較不同批量下的 BatchNorm 統計。"""

import copy

import torch
from torch import nn


def _tracked_layers(model: nn.Module) -> dict[str, nn.BatchNorm2d]:
    return {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, nn.BatchNorm2d) and layer.track_running_stats
    }


@torch.no_grad()
def compare_batches(model: nn.Module, images: torch.Tensor) -> dict[str, dict[str, int | float]]:
    """以同一組 CPU 影像比較批量 2 與 32，按層回傳更新次數與統計差距。"""
    if (
        not isinstance(images, torch.Tensor)
        or images.device.type != "cpu"
        or images.dtype != torch.float32
        or images.ndim != 4
        or images.shape[:2] != (32, 3)
        or min(images.shape[2:]) == 0
        or not torch.isfinite(images).all()
    ):
        raise ValueError("影像須為有限值的 CPU float32 張量，形狀為 (32, 3, H, W)，H、W 皆為正")

    initial = _tracked_layers(model)
    if not initial:
        raise ValueError("模型須至少包含一層追蹤統計的 BatchNorm2d")

    def run(batch_size: int) -> dict[str, nn.BatchNorm2d]:
        replica = copy.deepcopy(model).train()
        for batch in images.split(batch_size):
            replica(batch.clone())
        return _tracked_layers(replica)

    small = run(2)
    large = run(32)
    result = {}
    for name, layer in initial.items():
        start = layer.num_batches_tracked.item()
        a, b = small[name], large[name]
        result[name] = {
            "updates_2": a.num_batches_tracked.item() - start,
            "updates_32": b.num_batches_tracked.item() - start,
            "mean_gap": (a.running_mean - b.running_mean).abs().mean().item(),
            "var_gap": (a.running_var - b.running_var).abs().mean().item(),
        }
    return result
