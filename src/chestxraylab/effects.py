from numbers import Real

import numpy as np

from chestxraylab.bootstrap import patient_samples

_METHODS = ("median", "linear")
_METRICS = ("drop", "matched", "random", "flip")


def _probability(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("機率與閾值須為 [0, 1] 內的有限實數")
    return float(value)


def _image_effects(record: dict, threshold: float) -> np.ndarray:
    if not isinstance(record, dict):
        raise ValueError("每張影像須提供配對機率字典")
    original = _probability(record.get("original"))
    rows = []
    for method in _METHODS:
        variants = record.get(method)
        if not isinstance(variants, list) or len(variants) != 7:
            raise ValueError(f"{method} 須提供七張變體的機率")
        tube, matched, *controls = map(_probability, variants)
        rows.append(
            (
                original - tube,
                matched - tube,
                sum(controls) / len(controls) - tube,
                float(tube < threshold <= original),
            )
        )
    return np.asarray(rows)


def effects(records, patients, *, threshold, draws=2000):
    """依病人等權計算兩種遮蔽方法的配對效果與 95% 重抽區間。

    Args:
        records: 逐張影像的 T18 配對機率列表。
        patients: 與影像同序的病人識別字串列表。
        threshold: 判斷原圖陽性轉為遮管後陰性的固定閾值。
        draws: 共同重抽病人的輪數。

    Returns:
        各方法、各指標的點估計、區間上下界與有效輪數。
    """
    threshold = _probability(threshold)
    if not isinstance(records, list) or not isinstance(patients, list):
        raise ValueError("影像紀錄與病人須為列表")
    if not records or len(records) != len(patients):
        raise ValueError("影像紀錄與病人須非空且一一對應")

    groups: dict[str, list[np.ndarray]] = {}
    for record, patient in zip(records, patients, strict=True):
        if not isinstance(patient, str):
            raise ValueError("病人識別值必須是字串")
        groups.setdefault(patient, []).append(_image_effects(record, threshold))

    # 字典保留首次出現順序，每列是一位病人的兩種方法與四項指標。
    indices = patient_samples(list(groups), draws=draws)
    means = np.stack([np.mean(group, axis=0) for group in groups.values()])
    estimate = means.mean(axis=0)
    samples = np.stack([means[rows].mean(axis=0) for rows in indices])
    low, high = np.percentile(samples, [2.5, 97.5], axis=0, method="linear")
    return {
        method: {
            metric: {
                "estimate": float(estimate[i, j]),
                "low": float(low[i, j]),
                "high": float(high[i, j]),
                "valid": len(samples),
            }
            for j, metric in enumerate(_METRICS)
        }
        for i, method in enumerate(_METHODS)
    }
