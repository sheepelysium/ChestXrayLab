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


def test_c1_swapped_columns_preserve_class_order():
    """驗收標準 1：交換類別欄位後，逐類指標仍依輸入欄序回傳。"""
    targets = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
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
    _assert_float_list(result["auroc"], [0.25, 0.75])
    _assert_float_list(result["auprc"], [1 / 2, 5 / 6])
    _assert_float_list(result["prevalence"], [0.5, 0.5])
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(0.5)
    assert result["macro_auprc"] == pytest.approx(2 / 3)


def test_c1_tied_scores_group_equal_predictions():
    """驗收標準 1：全部分數相同時 AUROC 為 0.5，average precision 等於盛行率。"""
    targets = np.array([[1, 1], [0, 1], [0, 0], [0, 0]])
    scores = np.full((4, 2), 0.5)

    result = summarize(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {
        "auroc",
        "auprc",
        "prevalence",
        "macro_auroc",
        "macro_auprc",
    }
    _assert_float_list(result["auroc"], [0.5, 0.5])
    _assert_float_list(result["auprc"], [0.25, 0.5])
    _assert_float_list(result["prevalence"], [0.25, 0.5])
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(0.5)
    assert result["macro_auprc"] == pytest.approx(0.375)


def test_c1_all_fourteen_classes_and_macro_metrics():
    """驗收標準 1：完整回傳十四欄指標，macro 平均包含最後一欄。"""
    targets = np.array([[1] * 14, [0] * 14])
    scores = np.array([[1.0] * 13 + [0.0], [0.0] * 13 + [1.0]])

    result = summarize(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {
        "auroc",
        "auprc",
        "prevalence",
        "macro_auroc",
        "macro_auprc",
    }
    _assert_float_list(result["auroc"], [1.0] * 13 + [0.0])
    _assert_float_list(result["auprc"], [1.0] * 13 + [0.5])
    _assert_float_list(result["prevalence"], [0.5] * 14)
    assert isinstance(result["macro_auroc"], float)
    assert isinstance(result["macro_auprc"], float)
    assert result["macro_auroc"] == pytest.approx(13 / 14)
    assert result["macro_auprc"] == pytest.approx(27 / 28)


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


def test_c2_exclude_sensitivity_of_seventy_nine_percent():
    """驗收標準 2：一百個陽性只命中七十九個時未達 0.80，須降低閾值。"""
    targets = np.array([[1]] * 100 + [[0]])
    scores = np.array([[0.9]] * 79 + [[0.8]] + [[0.1]] * 20 + [[0.2]])

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.8])
    _assert_float_list(result["sensitivity"], [0.8])
    _assert_float_list(result["specificity"], [1.0])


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


def test_c2_all_fourteen_class_thresholds():
    """驗收標準 2：十四欄均須依欄序回傳閾值、敏感度及特異度。"""
    targets = np.array([[1] * 14, [0] * 14])
    scores = np.array([[1.0] * 13 + [0.0], [0.0] * 13 + [1.0]])

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [1.0] * 13 + [0.0])
    _assert_float_list(result["sensitivity"], [1.0] * 14)
    _assert_float_list(result["specificity"], [1.0] * 13 + [0.0])


def test_c2_specificity_counts_multiple_false_positives():
    """驗收標準 2：陰性分數等於或高於閾值均計為假陽性，特異度為三分之一。"""
    targets = np.array([[1]] * 5 + [[0]] * 3)
    scores = np.array(
        [[0.9], [0.8], [0.7], [0.5], [0.1], [0.4999], [0.5], [0.5001]]
    )

    result = validation_thresholds(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {"threshold", "sensitivity", "specificity"}
    _assert_float_list(result["threshold"], [0.5])
    _assert_float_list(result["sensitivity"], [0.8])
    _assert_float_list(result["specificity"], [1 / 3])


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
            np.array([[1, 0], [0, 1]]),
            np.array([[0.9, 0.2], [0.3, 0.8], [0.7, 0.4]]),
            id="extra-score-row",
        ),
        pytest.param(
            np.array([[1, 0], [0, 1]]),
            np.array([[0.9, 0.2, 0.7], [0.3, 0.8, 0.4]]),
            id="extra-score-column",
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
    ("targets", "scores"),
    [
        pytest.param(
            [[1, 0], [0, 1]],
            np.array([[0.9, 0.2], [0.3, 0.8]]),
            id="targets-list",
        ),
        pytest.param(
            np.array([[1, 0], [0, 1]]),
            [[0.9, 0.2], [0.3, 0.8]],
            id="scores-list",
        ),
        pytest.param(
            [[1, 0], [0, 1]],
            [[0.9, 0.2], [0.3, 0.8]],
            id="both-lists",
        ),
    ],
)
def test_c3_reject_nested_lists(evaluate, targets, scores):
    """驗收標準 3：兩個函式都拒絕以巢狀 list 傳入的標籤或分數。"""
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
        pytest.param(-0.0001, id="slightly-below-zero"),
        pytest.param(1.0001, id="slightly-above-one"),
        pytest.param(np.nextafter(0.0, -np.inf), id="next-float-below-zero"),
        pytest.param(np.nextafter(1.0, np.inf), id="next-float-above-one"),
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


def _assert_exact_observed_thresholds(targets, scores, thresholds, sensitivities, specificities):
    result = validation_thresholds(targets.copy(), scores.copy())

    assert isinstance(result, dict)
    assert set(result) == {'threshold', 'sensitivity', 'specificity'}
    assert isinstance(result['threshold'], list)
    assert all(isinstance(value, float) for value in result['threshold'])
    assert result['threshold'] == thresholds
    _assert_float_list(result['sensitivity'], sensitivities)
    _assert_float_list(result['specificity'], specificities)

    for column, threshold in enumerate(result['threshold']):
        observed = scores[:, column]
        positive = targets[:, column] == 1
        negative = targets[:, column] == 0
        assert np.any(observed == threshold)
        predicted = observed >= threshold
        sensitivity = np.count_nonzero(predicted & positive) / np.count_nonzero(positive)
        specificity = np.count_nonzero(~predicted & negative) / np.count_nonzero(negative)
        assert result['sensitivity'][column] == pytest.approx(sensitivity)
        assert result['specificity'][column] == pytest.approx(specificity)
        assert sensitivity >= 0.8
        higher = observed[observed > threshold]
        if higher.size:
            next_threshold = higher.min()
            higher_hits = np.count_nonzero((observed >= next_threshold) & positive)
            assert higher_hits / np.count_nonzero(positive) < 0.8


@pytest.mark.parametrize(
    ('targets', 'scores', 'thresholds', 'sensitivities', 'specificities'),
    [
        pytest.param(
            [[1, 1]] * 5 + [[0, 0]] * 2,
            [
                [0.9, 0.4],
                [0.8, 0.4],
                [0.7, 0.4],
                [0.6, 0.4],
                [0.1, 0.4],
                [0.6, 0.3],
                [0.2, 0.3],
            ],
            [0.6, 0.4], [0.8, 1.0], [0.5, 1.0],
            id='original-ties',
        ),
        pytest.param(
            [[1], [0], [1], [1], [0]],
            [[0.9], [0.7], [0.5], [0.8], [0.2]],
            [0.5], [1.0], [0.5],
            id='original-three-positives',
        ),
        pytest.param(
            [[1]] * 4 + [[0]] * 2,
            [[0.9], [0.8], [0.7], [0.6], [0.65], [0.1]],
            [0.6], [1.0], [0.5],
            id='original-four-positives',
        ),
        pytest.param(
            [[1]] * 100 + [[0]],
            [[0.9]] * 79 + [[0.8]] + [[0.1]] * 20 + [[0.2]],
            [0.8], [0.8], [1.0],
            id='original-seventy-nine-percent',
        ),
        pytest.param(
            [[1, 0], [1, 1], [0, 1], [0, 1], [0, 0]],
            [[0.9, 0.7], [0.8, 0.9], [0.4, 0.8], [0.3, 0.6], [0.1, 0.2]],
            [0.8, 0.6], [1.0, 1.0], [1.0, 0.5],
            id='original-independent-columns',
        ),
        pytest.param(
            [[1, 1], [0, 0]],
            [[0.0, 1.0], [1.0, 0.0]],
            [0.0, 1.0], [1.0, 1.0], [0.0, 1.0],
            id='original-endpoints',
        ),
        pytest.param(
            [[1] * 14, [0] * 14],
            [[1.0] * 13 + [0.0], [0.0] * 13 + [1.0]],
            [1.0] * 13 + [0.0], [1.0] * 14, [1.0] * 13 + [0.0],
            id='original-fourteen-columns',
        ),
        pytest.param(
            [[1]] * 5 + [[0]] * 3,
            [[0.9], [0.8], [0.7], [0.5], [0.1], [0.4999], [0.5], [0.5001]],
            [0.5], [0.8], [1 / 3],
            id='original-multiple-false-positives',
        ),
    ],
)
def test_c2_original_thresholds_are_exact_and_reproducible(
    targets, scores, thresholds, sensitivities, specificities
):
    """驗收標準 2：原有各案例的閾值須精確等於觀察值，且能重現兩項比率。"""
    _assert_exact_observed_thresholds(
        np.array(targets), np.array(scores), thresholds, sensitivities, specificities
    )


def test_c2_actual_sensitivity_five_of_six():
    """驗收標準 2：六個陽性命中五個時，實際敏感度為 5/6。"""
    targets = np.array([[1]] * 6 + [[0]] * 2)
    scores = np.array([[0.9], [0.8], [0.7], [0.6], [0.5], [0.1], [0.55], [0.2]])
    _assert_exact_observed_thresholds(targets, scores, [0.5], [5 / 6], [0.5])


def test_c2_tied_boundary_hits_nine_of_ten():
    """驗收標準 2：同分陽性跨越目標時全部保留，實際敏感度為 0.9。"""
    targets = np.array([[1]] * 10 + [[0]] * 3)
    scores = np.array(
        [[0.99], [0.95], [0.9], [0.85], [0.8], [0.75], [0.7],
         [0.6], [0.6], [0.1], [0.6], [0.65], [0.2]]
    )
    _assert_exact_observed_thresholds(targets, scores, [0.6], [0.9], [1 / 3])


@pytest.mark.parametrize(
    'order',
    [
        pytest.param(list(range(16)), id='positives-first'),
        pytest.param(list(reversed(range(16))), id='negatives-first'),
        pytest.param(
            [14, 3, 10, 0, 15, 12, 5, 2, 13, 8, 1, 11, 6, 9, 4, 7],
            id='interleaved',
        ),
    ],
)
def test_c2_fourteen_positives_require_twelve_hits(order):
    """驗收標準 2：不同排列下十四個陽性都須命中十二個，十一個仍未達標。"""
    targets = np.array([[1]] * 14 + [[0]] * 2)
    scores = np.array(
        [[0.99], [0.96], [0.93], [0.9], [0.87], [0.84], [0.81],
         [0.78], [0.75], [0.72], [0.69], [0.66], [0.3], [0.1],
         [0.67], [0.65]]
    )
    _assert_exact_observed_thresholds(
        targets[order], scores[order], [0.66], [12 / 14], [0.5]
    )


@pytest.mark.parametrize(
    'boundary',
    [
        pytest.param(float(np.nextafter(0.8, 0.0)), id='immediately-below-0.8'),
        pytest.param(0.8, id='exactly-0.8'),
        pytest.param(float(np.nextafter(0.8, 1.0)), id='immediately-above-0.8'),
    ],
)
def test_c2_adjacent_observed_scores_remain_distinct(boundary):
    """驗收標準 2：精確區分 0.8 兩側相鄰浮點分數，僅保留真正同分者。"""
    below = float(np.nextafter(boundary, 0.0))
    above = float(np.nextafter(boundary, 1.0))
    targets = np.array([[0], [1], [1], [0], [1], [0], [1], [1]])
    scores = np.array(
        [[below], [above], [0.99], [boundary], [below], [above], [boundary], [0.95]]
    )
    _assert_exact_observed_thresholds(targets, scores, [boundary], [0.8], [1 / 3])


@pytest.mark.parametrize(
    ('high_count', 'boundary_count', 'threshold', 'sensitivity', 'specificity'),
    [
        pytest.param(79, 2, 0.45, 0.81, 0.5, id='below-target-then-above'),
        pytest.param(80, 1, 0.91, 0.8, 1.0, id='exact-target'),
        pytest.param(81, 1, 0.91, 0.81, 1.0, id='above-target'),
    ],
)
def test_c2_sensitivity_on_both_sides_of_fixed_target(
    high_count, boundary_count, threshold, sensitivity, specificity
):
    """驗收標準 2：區分 0.79、0.80 與 0.81，回報最高合格閾值的實際敏感度。"""
    targets = np.array([[1]] * 100 + [[0], [0]])
    scores = np.array(
        [[0.91]] * high_count
        + [[0.45]] * boundary_count
        + [[0.1]] * (100 - high_count - boundary_count)
        + [[0.45], [0.2]]
    )
    _assert_exact_observed_thresholds(
        targets, scores, [threshold], [sensitivity], [specificity]
    )


@pytest.mark.parametrize(
    'columns',
    [pytest.param([0, 1, 2], id='original-order'), pytest.param([2, 0, 1], id='rotated')],
)
def test_c2_three_imbalanced_columns_reproduce_independent_rates(columns):
    """驗收標準 2：三欄陽性數及位置不同，交換欄序仍能逐欄重現閾值與比率。"""
    targets = np.array(
        [
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0],
            [1, 1, 1],
            [1, 1, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
    )
    scores = np.array(
        [
            [0.99, 0.9, 0.95],
            [0.95, 0.99, 0.85],
            [0.9, 0.85, 0.9],
            [0.85, 0.5, 0.8],
            [0.8, 0.7, 0.85],
            [0.75, 0.6, 0.7],
            [0.7, 0.4, 0.8],
            [0.6, 0.5, 0.6],
            [0.6, 0.1, 0.2],
            [0.1, 0.3, 0.5],
            [0.6, 0.2, 0.4],
            [0.2, 0.1, 0.3],
        ]
    )
    thresholds = [0.6, 0.5, 0.8]
    sensitivities = [9 / 10, 5 / 6, 4 / 5]
    specificities = [1 / 2, 4 / 6, 5 / 7]
    _assert_exact_observed_thresholds(
        targets[:, columns],
        scores[:, columns],
        [thresholds[i] for i in columns],
        [sensitivities[i] for i in columns],
        [specificities[i] for i in columns],
    )


def test_c1_valid_single_column_summary():
    """驗收標準 1：合法單欄矩陣回傳單元素逐類指標及對應的 macro 值。"""
    targets = np.array([[1], [0], [1], [0]])
    scores = np.array([[0.9], [0.8], [0.7], [0.1]])
    result = summarize(targets, scores)

    assert isinstance(result, dict)
    assert set(result) == {'auroc', 'auprc', 'prevalence', 'macro_auroc', 'macro_auprc'}
    _assert_float_list(result['auroc'], [0.75])
    _assert_float_list(result['auprc'], [5 / 6])
    _assert_float_list(result['prevalence'], [0.5])
    assert isinstance(result['macro_auroc'], float)
    assert isinstance(result['macro_auprc'], float)
    assert result['macro_auroc'] == pytest.approx(0.75)
    assert result['macro_auprc'] == pytest.approx(5 / 6)


def test_c2_valid_single_column_threshold_result():
    """驗收標準 2：合法單欄矩陣回傳單元素閾值及可重現的敏感度與特異度。"""
    targets = np.array([[1], [0], [1], [0]])
    scores = np.array([[0.9], [0.8], [0.7], [0.1]])
    _assert_exact_observed_thresholds(targets, scores, [0.7], [1.0], [0.5])
