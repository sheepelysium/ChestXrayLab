"""以病人為單位重抽，估計分類指標或兩版本配對差的百分位區間。"""

from collections.abc import Iterator, Sequence
from numbers import Integral

import numpy as np

from chestxraylab.evaluation import summarize

_Record = dict[str, float | int | None]


def _draw_indices(groups: list[np.ndarray], draws: int) -> Iterator[np.ndarray]:
    rng = np.random.default_rng(42)
    count = len(groups)
    for _ in range(draws):
        selected = rng.integers(0, count, size=count)
        yield np.concatenate([groups[i] for i in selected])


def patient_samples(
    patient_ids: Sequence[str] | np.ndarray, *, draws: int = 2000
) -> Iterator[np.ndarray]:
    """依病人首次出現的順序分群，每輪有放回地抽取與病人數相同的群。

    Args:
        patient_ids: 每張影像對應的病人識別字串。
        draws: 重抽輪數，須為正整數。

    Returns:
        逐輪產生一維影像索引的迭代器，保留抽取順序、群內列序與重複影像。
    """
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws <= 0:
        raise ValueError("draws 必須是正整數")
    # 保留原始型別，避免混合序列中的數字被 NumPy 自動轉成字串。
    ids = np.asarray(patient_ids, dtype=object)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("patient_ids 必須是非空的一維字串序列")
    rows: dict[str, list[int]] = {}
    for index, patient in enumerate(ids):
        if not isinstance(patient, str):
            raise ValueError("病人識別值必須是字串")
        rows.setdefault(patient, []).append(index)
    groups = [np.asarray(indices, dtype=np.intp) for indices in rows.values()]
    return _draw_indices(groups, draws)


def _metrics(targets: np.ndarray, scores: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
    """回傳每類一列、兩欄依序為 AUROC 與 AUPRC 的指標或配對差。"""

    def evaluate(probabilities: np.ndarray) -> np.ndarray:
        summary = summarize(targets, probabilities)
        return np.column_stack((summary["auroc"], summary["auprc"]))

    values = evaluate(scores)
    if reference is not None:
        values -= evaluate(reference)
    return values


def _record(estimate: float, samples: np.ndarray) -> _Record:
    valid = samples[~np.isnan(samples)]
    low = high = None
    if valid.size:
        low, high = np.percentile(valid, [2.5, 97.5], method="linear").tolist()
    return {
        "estimate": float(estimate),
        "low": low,
        "high": high,
        "valid": valid.size,
        "draws": samples.size,
    }


def intervals(
    targets: np.ndarray,
    scores: np.ndarray,
    patient_ids: Sequence[str] | np.ndarray,
    *,
    reference: np.ndarray | None = None,
    draws: int = 2000,
) -> dict[str, _Record | list[_Record]]:
    """計算全資料點估計及按病人重抽的 95% 百分位區間。

    Args:
        targets: 形狀為 ``(N, C)`` 的二元標籤，每欄須同時有陽性與陰性。
        scores: 與標籤同形狀的預測機率。
        patient_ids: 與影像列一一對應的病人識別字串。
        reference: 同序同形的另一版機率。提供時以 scores 的指標減去該版指標。
        draws: 重抽輪數，無效輪不補抽。

    Returns:
        逐類與等權 macro 的 AUROC、AUPRC 點估計、區間、有效與總輪數。
        零有效輪的區間上下界均為 None。
    """
    indices = patient_samples(patient_ids, draws=draws)
    estimates = _metrics(targets, scores, reference)
    if len(patient_ids) != targets.shape[0]:
        raise ValueError("patient_ids 長度必須等於影像列數")

    samples = np.full((draws, *estimates.shape), np.nan)
    for draw, rows in enumerate(indices):
        labels = targets[rows]
        valid = labels.min(axis=0) != labels.max(axis=0)
        if not valid.any():
            continue
        selection = np.ix_(rows, valid)
        samples[draw, valid] = _metrics(
            labels[:, valid],
            scores[selection],
            None if reference is None else reference[selection],
        )

    # 任一欄缺少陽性或陰性時，NaN 讓該輪的 macro 也失效，其他欄仍各自計算。
    macro_samples = samples.mean(axis=1)
    result: dict[str, _Record | list[_Record]] = {}
    for i, name in enumerate(("auroc", "auprc")):
        result[f"macro_{name}"] = _record(estimates[:, i].mean(), macro_samples[:, i])
        result[name] = [
            _record(estimate, samples[:, column, i])
            for column, estimate in enumerate(estimates[:, i])
        ]
    return result
