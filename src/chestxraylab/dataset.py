"""訓練用的資料集：從 512 px 快取讀影像，從鎖定的切分表決定每張圖屬於哪一組。

模型能拿到的只有影像與 14 類標籤。病人編號、檔名、拍攝方式等欄位留在 ``frame`` 裡，
只用來把預測結果對回影像與做分群報告，不會進到 ``__getitem__`` 的輸出（規格第 8 節第 3 條）。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from chestxraylab.cache import CACHE_DIR
from chestxraylab.data import CLASSES, IMAGE_COL, PATIENT_COL, load_metadata
from chestxraylab.split import load_split

TUNING_SPLITS: tuple[str, ...] = ("train", "val")


def load_split_frame(split: str) -> pd.DataFrame:
    """讀取某一組的影像清單與中繼資料。

    Args:
        split: ``"train"``、``"val"`` 或 ``"test"``。

    Returns:
        該組每張影像一列（依檔名排序、索引從 0 開始），欄位與 ``load_metadata`` 相同。

    Raises:
        ValueError: ``split`` 不是三組之一。
    """
    if split not in (*TUNING_SPLITS, "test"):
        raise ValueError(f"未知的組別: {split}")
    table = load_split()
    keys = [IMAGE_COL, PATIENT_COL]
    expected = table.loc[table["split"] == split, keys]
    frame = load_metadata().merge(expected, on=keys, validate="one_to_one")
    if len(frame) != len(expected):
        raise ValueError(f"{split} 的中繼資料與鎖定的影像或病人不符")
    return frame.sort_values(IMAGE_COL).reset_index(drop=True)


class ChestXrayDataset(Dataset):
    """回傳 ``(影像, 標籤)`` 的資料集。

    Args:
        frame: ``load_split_frame`` 的結果；列的順序就是資料集的順序。
        transform: 套在灰階 PIL 影像上的轉換，回傳 tensor。
        image_dir: 影像所在目錄，預設為 512 px 快取。
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        transform: Callable[[Image.Image], torch.Tensor],
        image_dir: Path = CACHE_DIR,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.image_dir = image_dir
        self._names = self.frame[IMAGE_COL].tolist()
        self._labels = torch.from_numpy(
            self.frame[list(CLASSES)].to_numpy(dtype=np.float32, copy=True)
        )

    def __len__(self) -> int:
        return len(self._names)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """回傳第 ``index`` 張的影像 tensor 與 14 類 0/1 標籤（順序同 ``CLASSES``）。"""
        with Image.open(self.image_dir / self._names[index]) as image:
            pixels = self.transform(image)
        return pixels, self._labels[index]
