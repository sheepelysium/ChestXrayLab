from collections import Counter
from fractions import Fraction

import numpy as np

_IMAGE_SIZE = 1024


def _peak_center(heatmap: np.ndarray) -> tuple[Fraction, Fraction]:
    """依原始精度找出列優先的第一個峰值，回傳原圖格心座標。"""
    if (
        not isinstance(heatmap, np.ndarray)
        or heatmap.ndim != 2
        or heatmap.size == 0
        or heatmap.dtype.kind not in "iuf"
        or not np.isfinite(heatmap).all()
    ):
        raise ValueError("有標框的影像與類別須有非空二維有限實數熱力圖")

    rows, cols = heatmap.shape
    row, col = divmod(int(np.argmax(heatmap)), cols)
    return (
        Fraction((2 * col + 1) * _IMAGE_SIZE, 2 * cols),
        Fraction((2 * row + 1) * _IMAGE_SIZE, 2 * rows),
    )


def _coordinate(value: float) -> Fraction:
    """保留輸入的精確值，避免極小正寬高在計算框界時消失。"""
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return Fraction(*value.as_integer_ratio())
    raise ValueError("框座標必須為有限實數")


def pointing_game(heatmaps, boxes):
    """依標註框計算各類熱力圖最亮點的命中率。

    Args:
        heatmaps: 以 (image_id, label) 為鍵的二維熱力圖字典。
        boxes: 同鍵的原圖 (x, y, w, h) 框清單字典，左上含、右下不含。

    Returns:
        各標註類別的 hits、count 和 rate，每張影像每類只計一次。

    Raises:
        ValueError: 必要熱力圖缺失或無效、框清單為空或框無效。
    """
    hits = Counter()
    counts = Counter()
    for key, candidates in boxes.items():
        if not candidates:
            raise ValueError(f"{key} 的框清單不可為空")
        px, py = _peak_center(heatmaps.get(key))
        hit = False
        for box in candidates:
            if not isinstance(box, (tuple, list, np.ndarray)) or np.shape(box) != (4,):
                raise ValueError(f"{key} 的框須恰有四欄")
            x, y, width, height = map(_coordinate, box)
            if width <= 0 or height <= 0:
                raise ValueError(f"{key} 的框寬高必須為正")
            if x <= px < x + width and y <= py < y + height:
                hit = True

        _, label = key
        hits[label] += int(hit)
        counts[label] += 1

    return {
        label: {"hits": hits[label], "count": count, "rate": hits[label] / count}
        for label, count in counts.items()
    }
