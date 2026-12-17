"""評測指標。M2 只需要 macro AUROC（早停與選模型用）；其餘指標與 bootstrap 在 M3 加入。"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from chestxraylab.data import CLASSES


def per_class_auroc(
    targets: np.ndarray, scores: np.ndarray, classes: tuple[str, ...] = CLASSES
) -> dict[str, float]:
    """逐類計算 AUROC。

    Args:
        targets: ``(N, C)`` 的 0/1 標籤。
        scores: ``(N, C)`` 的模型分數（機率或 logit 都可以，AUROC 只看排序）。
        classes: 各欄對應的類別名稱。

    Returns:
        類別名稱到 AUROC 的對應；某一類只有陽性或只有陰性時無法計算，值為 ``nan``。
    """
    out: dict[str, float] = {}
    for i, name in enumerate(classes):
        column = targets[:, i]
        if column.min() == column.max():
            out[name] = float("nan")
        else:
            out[name] = float(roc_auc_score(column, scores[:, i]))
    return out


def macro_auroc(targets: np.ndarray, scores: np.ndarray) -> float:
    """各類 AUROC 的平均（每一類權重相同，不管陽性有多少張）。

    Raises:
        ValueError: 有任何一類無法計算 AUROC。
    """
    values = per_class_auroc(targets, scores, tuple(str(i) for i in range(targets.shape[1])))
    if any(np.isnan(v) for v in values.values()):
        raise ValueError("有類別只有單一種標籤，無法計算 macro AUROC")
    return float(np.mean(list(values.values())))
