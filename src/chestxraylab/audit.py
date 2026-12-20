"""氣胸陽性影像的胸管分群統計與獨立拍攝方式稽核。"""

from numbers import Integral, Real

import numpy as np

from chestxraylab.bootstrap import patient_samples


def _interval(values: list[float]) -> list[float | None]:
    if not values:
        return [None, None]
    return np.percentile(values, [2.5, 97.5], method="linear").tolist()


def _group(hits: np.ndarray, ids: np.ndarray, samples: list[float]) -> dict:
    tp = int(hits.sum())
    return {
        "images": hits.size,
        "patients": len(set(ids)),
        "tp": tp,
        "fn": hits.size - tp,
        "recall": tp / hits.size if hits.size else None,
        "auroc": None,
        "recall_interval": _interval(samples),
        "valid": len(samples),
    }


def tube_recall(scores, drains, patient_ids, *, threshold, draws=2000) -> dict:
    """以病人為單位共同重抽，按影像計算兩組召回率與配對差。

    Args:
        scores: 已知氣胸陽性影像的一維機率。
        drains: 逐張標記，1 表示有管，0 表示無管，None 表示未標註。
        patient_ids: 逐張對應的病人識別字串。
        threshold: 在 val 固定的閾值，等於閾值也算命中。
        draws: 重抽次數，無效輪不補抽。

    Returns:
        兩組統計、有管減無管的召回率差、各自的 95% 區間與有效輪數。
    """
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws <= 0:
        raise ValueError("draws 必須是正整數")
    if not isinstance(threshold, Real) or not 0 <= threshold <= 1:
        raise ValueError("threshold 必須是 [0, 1] 內的有限機率")
    scores = np.asarray(scores)
    drains = np.asarray(drains, dtype=object)
    ids = np.asarray(patient_ids, dtype=object)
    if scores.ndim != 1 or not scores.shape == drains.shape == ids.shape:
        raise ValueError("scores、drains 和 patient_ids 必須是一維且等長")
    if scores.dtype.kind not in "biuf" or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("scores 必須是 [0, 1] 內的有限機率")
    if not all(isinstance(patient, str) for patient in ids):
        raise ValueError("病人識別值必須是字串")
    if any(d is not None and (not isinstance(d, Real) or d not in (0, 1)) for d in drains):
        raise ValueError("胸管標記只允許 0、1 或 None")

    annotated = np.array([d is not None for d in drains], dtype=bool)
    ids = ids[annotated]
    tube = drains[annotated].astype(bool)
    # 用零維陣列保留閾值精度，避免 NumPy 將 Python 浮點數降至分數的精度。
    hits = scores[annotated] >= np.asarray(threshold)
    with_tube, without_tube, differences = [], [], []
    if ids.size:
        for rows in patient_samples(ids, draws=draws):
            mask = tube[rows]
            sampled = hits[rows]
            tube_hits, no_tube_hits = sampled[mask], sampled[~mask]
            if tube_hits.size:
                with_tube.append(float(tube_hits.mean()))
            if no_tube_hits.size:
                without_tube.append(float(no_tube_hits.mean()))
            if tube_hits.size and no_tube_hits.size:
                differences.append(with_tube[-1] - without_tube[-1])

    present = _group(hits[tube], ids[tube], with_tube)
    absent = _group(hits[~tube], ids[~tube], without_tube)
    difference = None
    if present["images"] and absent["images"]:
        difference = present["recall"] - absent["recall"]
    return {
        "tube": present,
        "no_tube": absent,
        "unannotated": scores.size - ids.size,
        "auroc_reason": "無法估計（無陰性）",
        "difference": difference,
        "interval": _interval(differences),
        "valid": len(differences),
    }


def _views(values) -> np.ndarray:
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or not all(isinstance(v, str) and v in ("PA", "AP") for v in values):
        raise ValueError("拍攝方式只允許 PA 或 AP")
    return values


def view_baseline(train_views, train_targets, views) -> np.ndarray:
    """只用 train 各拍攝方式的逐類陽性比例作獨立稽核，不供影像模型使用。

    Args:
        train_views: 訓練影像的拍攝方式。
        train_targets: 與訓練影像對齊的二維二元標籤。
        views: 依輸出順序查詢的拍攝方式。

    Returns:
        每筆查詢一列、每類一欄的機率矩陣。
    """
    targets = np.asarray(train_targets)
    if not targets.size:
        raise ValueError("empty train_targets")
    if targets.ndim != 2 or targets.dtype.kind not in "biuf" or not np.isin(targets, [0, 1]).all():
        raise ValueError("train_targets 必須是二維 0/1 矩陣")
    train = _views(train_views)
    if train.size != len(targets):
        raise ValueError("train_views 與 train_targets 列數不符")
    query = _views(views)
    result = np.empty((query.size, targets.shape[1]))
    for view in set(query):
        rows = train == view
        if not rows.any():
            raise ValueError(f"訓練集沒有拍攝方式 {view}")
        result[query == view] = targets[rows].mean(axis=0, dtype=np.float64)
    return result
