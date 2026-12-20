"""共用分類前向的 ViT Grad-CAM。"""

from math import isqrt

import numpy as np
import torch
from torch import Tensor, nn


def predict_with_maps(
    model: nn.Module,
    pixels: Tensor,
    layer: nn.Module | None,
    requests: list[tuple[int, int]],
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """回傳全批機率與指定列、類別的原始 patch 熱圖。"""
    with torch.set_grad_enabled(bool(requests)):
        if requests:
            if layer is None:
                raise ValueError("產生熱圖需要指定 norm1 層")
            tokens: Tensor

            def capture(module, args, output):
                nonlocal tokens
                tokens = output

            with layer.register_forward_hook(capture):
                logits = model(pixels.detach().clone().requires_grad_(True))
        else:
            logits = model(pixels)

        scores = logits.detach()
        if not torch.isfinite(scores).all():
            raise ValueError("logits 含非有限值")
        probs = scores.float().sigmoid().cpu().numpy()
        maps = {}
        for index, (row, label) in enumerate(requests):
            # 僅求至該層的梯度，最後一個請求完成即可釋放計算圖。
            (gradient,) = torch.autograd.grad(
                logits[row, label], tokens, retain_graph=index + 1 < len(requests)
            )
            weights = gradient[row, 1:].float().mean(dim=0)
            patches = tokens.detach()[row, 1:].float()
            side = isqrt(patches.shape[0])
            heatmap = (patches * weights).sum(dim=-1).relu().reshape(side, side)
            if not torch.isfinite(heatmap).all():
                raise ValueError("熱圖含非有限值")
            maps[row, label] = heatmap.cpu().numpy()
        return probs, maps
