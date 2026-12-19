import numpy as np
import pytest

from chestxraylab.evaluation import summarize, validation_thresholds


def _assert_float_list(actual, expected):
    assert isinstance(actual, list)
    assert all(isinstance(value, float) for value in actual)
    assert actual == pytest.approx(expected)


def test_c1_per_class_and_macro_metrics():
    """驗收標準 1：依欄序回傳 AUROC、average precision、盛行率及 macro 指標。"""
    targets = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    scores = np.array([[0.9, 0.9], [0.8, 0.8], [0.7, 0.7], [0.1, 0.1]])

    result = summarize(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {
        "auroc",
        "auprc",
        "prevalence",
        "macro_auroc",
        "macro_auprc",
    }
    _assert_float_list(result["auroc"], [0.75, 0.25])
    _assert_float_list(result["auprc"], [5 / 6, 1 / 2])
    _assert_float_list(result["prevalence"], [0.5, 0.5])
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(0.5)
    assert result["macro_auprc"] == pytest.approx(2 / 3)


def test_c1_unequal_prevalence_and_macro_average():
    """驗收標準 1：逐欄計算不同盛行率，macro 採各欄指標的算術平均。"""
    targets = np.array([[1, 0], [0, 1], [0, 1], [0, 1]])
    scores = np.array([[1.0, 1.0], [0.8, 0.8], [0.4, 0.4], [0.0, 0.0]])

    result = summarize(targets, scores)

    assert isinstance(result, dict)
    _assert_float_list(result["auroc"], [1.0, 0.0])
    _assert_float_list(result["auprc"], [1.0, 23 / 36])
    _assert_float_list(result["prevalence"], [0.25, 0.75])
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(0.5)
    assert result["macro_auprc"] == pytest.approx(59 / 72)


def test_c1_macro_auroc_averages_distinct_class_metrics():
    """驗收標準 1：逐欄 AUROC 為 1.0 與 0.5 時，macro AUROC 為 0.75。"""
    targets = np.array([[1, 0], [1, 0], [0, 1], [0, 0], [0, 0]])
    scores = np.array([[0.9, 0.8], [0.8, 0.9], [0.3, 0.6], [0.2, 0.4], [0.1, 0.2]])

    result = summarize(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {
        "auroc",
        "auprc",
        "prevalence",
        "macro_auroc",
        "macro_auprc",
    }
    _assert_float_list(result["auroc"], [1.0, 0.5])
    _assert_float_list(result["auprc"], [1.0, 1 / 3])
    _assert_float_list(result["prevalence"], [0.4, 0.2])
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(0.75)
    assert result["macro_auprc"] == pytest.approx(2 / 3)


def test_c1_independent_multilabel_targets_and_scores():
    """驗收標準 1：多標籤資料依各欄對應的標籤與分數獨立計算指標。"""
    targets = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    scores = np.array([[0.9, 0.4], [0.8, 0.3], [0.2, 0.9], [0.1, 0.1]])

    result = summarize(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {
        "auroc",
        "auprc",
        "prevalence",
        "macro_auroc",
        "macro_auprc",
    }
    _assert_float_list(result["auroc"], [1.0, 1.0])
    _assert_float_list(result["auprc"], [1.0, 1.0])
    _assert_float_list(result["prevalence"], [0.5, 0.5])
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(1.0)
    assert result["macro_auprc"] == pytest.approx(1.0)


def test_c2_highest_eligible_threshold_with_ties():
    """驗收標準 2：逐欄取敏感度至少 0.80 的最高觀察閾值，保留同分。"""
    targets = np.array([[1, 1]] * 5 + [[0, 0]] * 2)
    scores = np.array(
        [
            [0.9, 0.4],
            [0.8, 0.4],
            [0.7, 0.4],
            [0.6, 0.4],
            [0.1, 0.4],
            [0.6, 0.3],
            [0.2, 0.3],
        ]
    )

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.6, 0.4])
    _assert_float_list(result["sensitivity"], [0.8, 1.0])
    _assert_float_list(result["specificity"], [0.5, 1.0])


def test_c2_sensitivity_must_reach_target():
    """驗收標準 2：陽性數無法恰好達到 0.80 時仍須選擇最高合格閾值。"""
    targets = np.array([[1], [0], [1], [1], [0]])
    scores = np.array([[0.9], [0.7], [0.5], [0.8], [0.2]])

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.5])
    _assert_float_list(result["sensitivity"], [1.0])
    _assert_float_list(result["specificity"], [0.5])


def test_c2_four_positives_exclude_sensitivity_of_three_quarters():
    """驗收標準 2：四個陽性只命中三個時敏感度為 0.75，未達 0.80。"""
    targets = np.array([[1], [1], [1], [1], [0], [0]])
    scores = np.array([[0.9], [0.8], [0.7], [0.6], [0.65], [0.1]])

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.6])
    _assert_float_list(result["sensitivity"], [1.0])
    _assert_float_list(result["specificity"], [0.5])


def test_c2_independent_target_columns():
    """驗收標準 2：陽性位置及數量不同時，逐欄選取閾值並計算兩項比率。"""
    targets = np.array([[1, 0], [1, 1], [0, 1], [0, 1], [0, 0]])
    scores = np.array([[0.9, 0.7], [0.8, 0.9], [0.4, 0.8], [0.3, 0.6], [0.1, 0.2]])

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.8, 0.6])
    _assert_float_list(result["sensitivity"], [1.0, 1.0])
    _assert_float_list(result["specificity"], [1.0, 0.5])


def test_c2_accept_probability_endpoints():
    """驗收標準 2：合法分數 0 與 1 均可作為觀察閾值，等於閾值時判陽。"""
    targets = np.array([[1, 1], [0, 0]])
    scores = np.array([[0.0, 1.0], [1.0, 0.0]])

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.0, 1.0])
    _assert_float_list(result["sensitivity"], [1.0, 1.0])
    _assert_float_list(result["specificity"], [0.0, 1.0])


@pytest.mark.parametrize("evaluate", [summarize, validation_thresholds])
@pytest.mark.parametrize(
    ("targets", "scores"),
    [
        pytest.param(
            np.array([[1], [0], [1]]),
            np.array([[0.9], [0.2]]),
            id="different-row-count",
        ),
        pytest.param(
            np.array([[1, 0], [0, 1]]),
            np.array([[0.9], [0.2]]),
            id="different-column-count",
        ),
        pytest.param(
            np.array([1, 0]),
            np.array([0.9, 0.2]),
            id="one-dimensional",
        ),
        pytest.param(
            np.array([[[1, 0]], [[0, 1]]]),
            np.array([[[0.9, 0.2]], [[0.3, 0.8]]]),
            id="three-dimensional",
        ),
        pytest.param(
            np.empty((0, 2)),
            np.empty((0, 2)),
            id="empty-rows",
        ),
        pytest.param(
            np.empty((2, 0)),
            np.empty((2, 0)),
            id="empty-columns",
        ),
    ],
)
def test_c3_reject_invalid_shapes(evaluate, targets, scores):
    """驗收標準 3：兩個函式都拒絕形狀不符、非二維及空矩陣。"""
    with pytest.raises(ValueError):
        evaluate(targets, scores)


@pytest.mark.parametrize("evaluate", [summarize, validation_thresholds])
@pytest.mark.parametrize(
    "invalid_label",
    [
        pytest.param(-1, id="negative"),
        pytest.param(2, id="above-one"),
        pytest.param(0.5, id="fractional"),
        pytest.param(np.nan, id="nan"),
    ],
)
def test_c3_reject_nonbinary_targets(evaluate, invalid_label):
    """驗收標準 3：兩個函式都拒絕含有非二元標籤的矩陣。"""
    targets = np.array([[1, 0], [0, 1], [1, invalid_label]])
    scores = np.array([[0.9, 0.2], [0.3, 0.8], [0.7, 0.4]])

    with pytest.raises(ValueError):
        evaluate(targets, scores)


@pytest.mark.parametrize("evaluate", [summarize, validation_thresholds])
@pytest.mark.parametrize(
    "invalid_score",
    [
        pytest.param(-0.01, id="below-zero"),
        pytest.param(1.01, id="above-one"),
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="positive-infinity"),
        pytest.param(-np.inf, id="negative-infinity"),
    ],
)
def test_c3_reject_invalid_scores(evaluate, invalid_score):
    """驗收標準 3：兩個函式都拒絕越界及非有限分數。"""
    targets = np.array([[1, 0], [0, 1], [1, 0]])
    scores = np.array([[0.9, 0.2], [0.3, 0.8], [0.7, invalid_score]])

    with pytest.raises(ValueError):
        evaluate(targets, scores)


@pytest.mark.parametrize("evaluate", [summarize, validation_thresholds])
@pytest.mark.parametrize(
    "constant_label",
    [pytest.param(1, id="all-positive"), pytest.param(0, id="all-negative")],
)
@pytest.mark.parametrize("column", [0, 1])
def test_c3_reject_any_single_label_column(evaluate, constant_label, column):
    """驗收標準 3：任一欄全陽或全陰時，兩個函式都拋出 ValueError。"""
    targets = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    targets[:, column] = constant_label
    scores = np.array([[0.9, 0.2], [0.3, 0.8], [0.7, 0.4], [0.1, 0.6]])

    with pytest.raises(ValueError):
        evaluate(targets, scores)
