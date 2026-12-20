"""已對齊影像子集的固定閾值統計與病人重抽區間。"""

import numpy as np

from chestxraylab.bootstrap import intervals


def _ranking(targets, scores, patients, reference, draws):
    """只對有兩種標籤的欄位重抽，並保留完整欄序。"""
    valid = targets.min(axis=0) != targets.max(axis=0)
    if valid.all():
        return intervals(targets, scores, patients, reference=reference, draws=draws)

    missing = {"estimate": None, "low": None, "high": None, "valid": 0, "draws": int(draws)}
    ranking = {}
    for metric in ("auroc", "auprc"):
        ranking[metric] = [missing.copy() for _ in valid]
        ranking[f"macro_{metric}"] = missing.copy()

    if valid.any():
        partial = intervals(
            targets[:, valid],
            scores[:, valid],
            patients,
            reference=None if reference is None else reference[:, valid],
            draws=draws,
        )
        # 子集的 macro 不代表完整欄集，只取逐欄結果。
        for metric in ("auroc", "auprc"):
            for index, record in zip(np.flatnonzero(valid), partial[metric], strict=True):
                ranking[metric][index] = record
    return ranking


def group_metrics(
    targets: np.ndarray,
    scores: np.ndarray,
    patients: list[str],
    thresholds: np.ndarray,
    *,
    reference: np.ndarray | None = None,
    draws: int = 2000,
) -> dict:
    """依固定閾值統計每類影像，並按病人估計排序指標區間。

    Args:
        targets: 非空的 (N, C) 二元標籤。
        scores: 與標籤對齊的預測機率。
        patients: 每張影像的病人識別字串，保留重複與列序。
        thresholds: 各類已定案的閾值，等於閾值時判陽性。
        reference: 可選的同形機率，僅用於計算本版減參考版的排序指標差。
        draws: 病人重抽輪數。

    Returns:
        影像數、病人數、逐欄統計及排序區間，無法估計的數值以 None 表示。
    """
    images = len(targets)
    predicted = scores >= thresholds
    columns = []
    for labels, positive, threshold in zip(targets.T, predicted.T, thresholds, strict=True):
        actual = labels == 1
        positives = int(np.count_nonzero(actual))
        negatives = images - positives
        tp = int(np.count_nonzero(actual & positive))
        tn = int(np.count_nonzero(~actual & ~positive))
        columns.append(
            {
                "positives": positives,
                "prevalence": positives / images,
                "threshold": float(threshold),
                "tp": tp,
                "fn": positives - tp,
                "tn": tn,
                "fp": negatives - tn,
                "sensitivity": tp / positives if positives else None,
                "specificity": tn / negatives if negatives else None,
            }
        )
    return {
        "images": images,
        "patients": len(set(patients)),
        "columns": columns,
        "ranking": _ranking(targets, scores, patients, reference, draws),
    }
