"""多標籤分類指標與驗證集閾值。"""

from math import ceil

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _validate_inputs(targets: np.ndarray, scores: np.ndarray) -> None:
    if not isinstance(targets, np.ndarray) or not isinstance(scores, np.ndarray):
        raise ValueError("targets 與 scores 必須是 NumPy 陣列")
    if targets.ndim != 2 or targets.size == 0 or targets.shape != scores.shape:
        raise ValueError("targets 與 scores 必須是形狀相同的非空二維陣列")
    if targets.dtype.kind not in "biuf" or not np.all((targets == 0) | (targets == 1)):
        raise ValueError("targets 只能包含 0 或 1")
    if scores.dtype.kind not in "biuf" or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("scores 必須是 [0, 1] 內的有限機率")
    if np.any(targets.min(axis=0) == targets.max(axis=0)):
        raise ValueError("每一欄都必須同時包含陽性與陰性")


def summarize(targets: np.ndarray, scores: np.ndarray) -> dict[str, list[float] | float]:
    """逐類計算 AUROC、AUPRC（average precision）與盛行率。

    Args:
        targets: 形狀為 ``(N, C)`` 的二元標籤。
        scores: 與標籤同形狀的預測機率。

    Returns:
        依欄序排列的指標，以及 AUROC 和 AUPRC 各自的等權平均。

    Raises:
        ValueError: 輸入無效或任一欄只有一種標籤。
    """
    _validate_inputs(targets, scores)
    auroc = []
    auprc = []
    for labels, probabilities in zip(targets.T, scores.T, strict=True):
        auroc.append(float(roc_auc_score(labels, probabilities)))
        auprc.append(float(average_precision_score(labels, probabilities)))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "prevalence": targets.mean(axis=0, dtype=np.float64).tolist(),
        "macro_auroc": float(np.mean(auroc)),
        "macro_auprc": float(np.mean(auprc)),
    }


def validation_thresholds(targets: np.ndarray, scores: np.ndarray) -> dict[str, list[float]]:
    """逐類選出驗證集敏感度至少為 0.80 的最高觀察閾值。

    Args:
        targets: 僅限驗證集，形狀為 ``(N, C)`` 的二元標籤。
        scores: 同一驗證集對應的預測機率。

    Returns:
        依欄序排列的閾值、實際敏感度與特異度。分數等於閾值時判為陽性。

    Raises:
        ValueError: 輸入無效或任一欄只有一種標籤。
    """
    _validate_inputs(targets, scores)
    thresholds = []
    sensitivity = []
    specificity = []
    for labels, probabilities in zip(targets.T, scores.T, strict=True):
        positive = labels == 1
        positive_scores = probabilities[positive]
        # 至少要命中 k 個陽性，故最高合格閾值就是第 k 高的陽性分數。
        k = ceil(0.80 * positive_scores.size)
        threshold = np.partition(positive_scores, -k)[-k]
        thresholds.append(float(threshold))
        sensitivity.append(float(np.mean(positive_scores >= threshold)))
        specificity.append(float(np.mean(probabilities[~positive] < threshold)))

    return {"threshold": thresholds, "sensitivity": sensitivity, "specificity": specificity}
