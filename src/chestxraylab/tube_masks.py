"""胸管遮罩的輸入檢核。"""

import numpy as np


def checked_mask(
    image_id: str, split: str, mask_id: str, mask: np.ndarray, *, reviewed: bool
) -> np.ndarray:
    """驗證已複核的胸管遮罩，回傳保留快取座標的獨立布林副本。

    Raises:
        ValueError: 組別、影像鍵、複核狀態或遮罩不符合要求。
    """
    if not isinstance(split, str) or split not in ("train", "val"):
        raise ValueError("組別必須是 train 或 val")
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("影像鍵必須是非空白字串")
    if not isinstance(mask_id, str) or mask_id != image_id:
        raise ValueError("標註影像鍵必須與影像鍵一致")
    if reviewed is not True:
        raise ValueError("遮罩必須已複核")

    if not isinstance(mask, np.ndarray) or mask.shape != (512, 512):
        raise ValueError("遮罩必須是 512×512 的 NumPy 陣列")
    if mask.dtype.kind not in "biu":
        raise ValueError("遮罩必須是布林或整數陣列")
    # 對布林與整數而言，兩端值恰為 0 和 1 即可確認二元性與兩類皆存在。
    pixels = np.asarray(mask)
    if pixels.min() != 0 or pixels.max() != 1:
        raise ValueError("遮罩必須且只能包含 0 和 1 兩種值")
    return pixels.astype(np.bool_, copy=True)
