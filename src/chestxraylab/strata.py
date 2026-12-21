"""氣胸陽性影像依拍攝方式與胸管狀態交叉統計。"""

from statistics import fmean, median

import numpy as np

from chestxraylab.audit import _views, tube_recall


def _summarize(scores, drains, patients, *, threshold, draws) -> dict:
    """先由 T06 驗證整群，再用已標影像計算中位數與病人內差值。"""
    tube = tube_recall(scores, drains, patients, threshold=threshold, draws=draws)
    by_status = {1: [], 0: []}
    by_patient = {}
    for score, drain, patient in zip(scores, drains, patients, strict=True):
        if drain is None:
            continue
        value = float(score)
        by_status[drain].append(value)
        by_patient.setdefault(patient, {1: [], 0: []})[drain].append(value)

    differences = [
        fmean(pair[1]) - fmean(pair[0]) for pair in by_patient.values() if pair[1] and pair[0]
    ]
    return {
        "tube": tube,
        "median": [median(values) if values else None for values in by_status.values()],
        "paired_n": len(differences),
        "paired_mean": fmean(differences) if differences else None,
    }


def stratify(scores, drains, patients, views, *, threshold, draws=2000) -> dict:
    """依 PA、AP 分群，沿用同一模型在 val 固定的閾值。

    Args:
        scores: 氣胸陽性影像的預測機率。
        drains: 逐張胸管標記，1 有管、0 無管、None 未標。
        patients: 逐張對應的病人識別字串。
        views: 逐張對應的拍攝方式。
        threshold: 兩群共用的判定閾值。
        draws: 每群的病人重抽次數。

    Returns:
        各群的胸管統計、有管與無管中位數、配對人數及病人等權平均差。
    """
    views = _views(views)
    scores = np.asarray(scores)
    drains = np.asarray(drains, dtype=object)
    patients = np.asarray(patients, dtype=object)
    if not scores.shape == drains.shape == patients.shape == views.shape:
        raise ValueError("scores、drains、patients 和 views 必須是一維且等長")

    result = {}
    for view in ("PA", "AP"):
        rows = views == view
        result[view] = _summarize(
            scores[rows], drains[rows], patients[rows], threshold=threshold, draws=draws
        )
    return result
