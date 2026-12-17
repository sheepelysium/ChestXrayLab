"""影像前處理與資料增強。

輸入是 512 px 快取的灰階 PIL 影像，輸出是模型吃的 ``3×size×size`` float tensor。
訓練用隨機增強，驗證與測試用固定的縮放，不含任何隨機性。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torchvision.transforms import v2

INPUT_SIZE = 224


class GrayToThreeChannels(nn.Module):
    """把單色版影像複製成三個色版（預訓練骨幹的輸入是 RGB）。

    寫成 ``nn.Module`` 而不是 lambda，是因為 Windows 的 DataLoader 子行程需要能被 pickle 的物件。
    """

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """把 ``1×H×W`` 展開成 ``3×H×W``。"""
        return image.expand(3, -1, -1)


def build_transform(
    *,
    train: bool,
    mean: Sequence[float],
    std: Sequence[float],
    size: int = INPUT_SIZE,
) -> v2.Compose:
    """建立前處理流程。

    訓練時的增強都很保守：隨機裁切保留至少 70% 的面積、旋轉 ±7 度、亮度與對比 ±10%。
    不做左右翻轉，因為胸腔不是左右對稱的（心臟偏左），翻轉後的影像在現實中幾乎不會出現。

    Args:
        train: 是否為訓練用（含隨機增強）。
        mean: 正規化的平均值，來自預訓練模型的前處理設定。
        std: 正規化的標準差，來自預訓練模型的前處理設定。
        size: 輸出邊長。

    Returns:
        可直接套在 PIL 影像上的轉換。
    """
    if train:
        geometric = [
            v2.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomRotation(7),
            v2.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    else:
        geometric = [v2.Resize((size, size), antialias=True)]
    return v2.Compose(
        [
            v2.ToImage(),
            *geometric,
            v2.ToDtype(torch.float32, scale=True),
            GrayToThreeChannels(),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
