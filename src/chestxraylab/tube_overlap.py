"""原網格熱圖與胸管遮罩的重疊指標。"""

import numpy as np


def _axis_weights(cells: int, pixels: int) -> np.ndarray:
    """回傳每個熱格沿單軸被各遮罩像素覆蓋的比例。"""
    # 將全軸分成 cells * pixels 單位，兩組邊界都能用整數表示。
    starts = np.arange(cells, dtype=np.int64)[:, None] * pixels
    edges = np.arange(pixels, dtype=np.int64) * cells
    left = np.maximum(starts, edges)
    right = np.minimum(starts + pixels, edges + cells)
    return np.maximum(right - left, 0) / pixels


def overlap(heatmap: np.ndarray, mask: np.ndarray) -> dict[str, float | bool | None]:
    """計算同一視野的格心命中、能量占比、面積占比與富集度。

    Raises:
        ValueError: 熱圖或遮罩格式不符、熱度非有限或為負、遮罩缺前景或背景。
    """
    if (
        not isinstance(heatmap, np.ndarray)
        or heatmap.ndim != 2
        or not heatmap.size
        or heatmap.dtype.kind != "f"
        or not np.isfinite(heatmap).all()
        or (heatmap < 0).any()
    ):
        raise ValueError("熱圖須為非空、有限且非負的二維浮點陣列")
    if (
        not isinstance(mask, np.ndarray)
        or mask.ndim != 2
        or mask.dtype != np.bool_
        or not mask.any()
        or mask.all()
    ):
        raise ValueError("遮罩須為同時含前景與背景的二維布林陣列")

    area = float(mask.mean())
    rows, cols = heatmap.shape
    height, width = mask.shape
    row, col = divmod(int(heatmap.argmax()), cols)
    peak = heatmap[row, col]
    if peak == 0:
        return {"hit": None, "energy": None, "area": area, "enrichment": None}

    y = (2 * row + 1) * height // (2 * rows)
    x = (2 * col + 1) * width // (2 * cols)
    coverage = _axis_weights(rows, height) @ mask @ _axis_weights(cols, width).T
    # 先按峰值等比縮放，避免有限熱度加總後溢位。
    weights = np.divide(heatmap, peak, dtype=np.result_type(heatmap.dtype, np.float64))
    energy = float((weights * coverage).sum() / weights.sum())
    return {"hit": bool(mask[y, x]), "energy": energy, "area": area, "enrichment": energy / area}
