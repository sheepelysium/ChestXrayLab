"""M7 胸管與平移對照的灰階影像遮蔽。"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_masks(shape, masks):
    """依列序比較相對座標，確保平移沒有裁切或變形。"""
    origins = set()
    for index, mask in enumerate(masks):
        if not isinstance(mask, np.ndarray) or mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError("遮罩須為與影像同形的布林陣列")
        if not mask.any() or mask.all():
            raise ValueError("遮罩須同時包含前景與背景")

        points = np.argwhere(mask)
        origin = tuple(points[0])
        relative = points - points[0]
        if index == 0:
            template = relative
        elif not np.array_equal(relative, template):
            raise ValueError("對照須為胸管遮罩的完整平移")
        elif np.any(mask & masks[0]):
            raise ValueError("對照不可與胸管交疊")
        elif origin in origins:
            raise ValueError("對照位置不可重複")
        origins.add(origin)


def _fill(image, mask):
    """以外圈中位數填補，再於有參考像素的列另算插值。"""
    windows = sliding_window_view(np.pad(mask, 1), (3, 3))
    ring = windows.any(axis=(-2, -1)) & ~mask
    median = image.copy()
    median[mask] = np.rint(np.median(image[ring]))

    linear = median.copy()
    for y in np.flatnonzero(mask.any(axis=1)):
        known = np.flatnonzero(~mask[y])
        if not known.size:
            continue
        x = np.flatnonzero(mask[y])
        # 將邊界外的查詢移到最近的已知點，沿用單側原值。
        query = x.clip(known[0], known[-1])
        right = known.searchsorted(query)
        left_x = known[np.maximum(right - 1, 0)]
        right_x = known[right]
        span = right_x - left_x
        # 用整數權重計算，避免先算斜率造成半整數捨入偏差。
        weight = query - left_x
        span = np.maximum(span, 1)
        values = (span - weight) * image[y, left_x] + weight * image[y, right_x]
        linear[y, x] = np.rint(values / span)
    return median, linear


def variants(image, tube, matched, random_masks):
    """回傳原圖副本及依胸管、匹配、隨機對照排列的兩組遮蔽圖。"""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("影像須為二維 uint8 陣列")
    if not isinstance(random_masks, list) or len(random_masks) != 5:
        raise ValueError("隨機對照須為含五個遮罩的列表")
    masks = [tube, matched, *random_masks]
    _validate_masks(image.shape, masks)

    medians, linears = [], []
    for mask in masks:
        median, linear = _fill(image, mask)
        medians.append(median)
        linears.append(linear)
    return {"original": image.copy(), "median": medians, "linear": linears}
