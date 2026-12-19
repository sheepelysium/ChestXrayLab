"""M2 單一步訓練與混合精度更新。

訓練迴圈 ``chestxraylab.train.fit`` 每拿到一個 batch 就呼叫一次 ``train_step``。
驗收方式：``uv run pytest tests/test_train_step.py`` 全部通過。
"""

from __future__ import annotations

import torch
from torch import nn


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    use_amp: bool,
) -> float:
    """用一個 batch 更新模型一次，回傳這個 batch 的 loss。

    呼叫前，``model`` 已經在訓練模式，``images`` 與 ``targets`` 已經在同一個裝置上。

    呼叫後必須成立：

    * 模型中 ``requires_grad=True`` 的參數依這個 batch 的梯度更新了一次；
      凍結的參數沒有變
    * 這次更新只用到這個 batch 的梯度，不受之前殘留的梯度影響
    * 前向計算與 loss 在 ``torch.autocast`` 的範圍內進行，
      裝置類型取自 ``images.device.type``，是否啟用由 ``use_amp`` 決定
    * 反向傳播與參數更新都經過 ``scaler``（``use_amp=False`` 時 ``scaler`` 是停用狀態，
      照樣經過它，行為等同一般的反向傳播與更新）

    Args:
        model: 輸入影像、輸出 logit 的模型。
        images: ``(batch, 3, H, W)`` 的影像。
        targets: ``(batch, 類別數)`` 的 0/1 標籤（float）。
        criterion: 損失函式，用法為 ``criterion(logits, targets)``，回傳純量。
        optimizer: 最佳化器。
        scaler: 混合精度用的梯度縮放器。
        use_amp: 是否啟用混合精度。

    Returns:
        這個 batch 的 loss，Python ``float``（更新參數之前算出來的那個值）。
    """
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, enabled=use_amp):
        loss = criterion(model(images), targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()
