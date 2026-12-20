"""M2 單一步訓練與混合精度更新。

訓練迴圈 ``chestxraylab.train.fit`` 每拿到一個 batch 就呼叫一次 ``train_step``。
驗收方式：``uv run pytest tests/test_train_step.py`` 全部通過。
"""

from __future__ import annotations

import torch
from torch import nn


def validate_micro_batch_size(size: int | None) -> None:
    """分段上限只接受正整數或 None。"""
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise ValueError("micro_batch_size 必須是正整數或 None")


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    use_amp: bool,
    micro_batch_size: int | None = None,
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
        micro_batch_size: 每段最多處理的影像數。分段時 criterion 須回傳逐樣本等權平均。

    Returns:
        這個 batch 的 loss，Python ``float``（更新參數之前算出來的那個值）。
    """
    validate_micro_batch_size(micro_batch_size)
    batch_size = len(images)
    if micro_batch_size is None or micro_batch_size >= batch_size:
        batches = ((images, targets),)
    else:
        batches = zip(images.split(micro_batch_size), targets.split(micro_batch_size), strict=True)

    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for x, y in batches:
        with torch.autocast(device_type=images.device.type, enabled=use_amp):
            loss = criterion(model(x), y)
        if len(x) != batch_size:
            loss = loss * (len(x) / batch_size)
        scaler.scale(loss).backward()
        total_loss = total_loss + loss.detach()
    scaler.step(optimizer)
    scaler.update()
    return total_loss.item()
