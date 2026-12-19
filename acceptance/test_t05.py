from hashlib import sha256
from numbers import Integral, Real

import numpy as np
import pytest

from chestxraylab.bootstrap import intervals, patient_samples


def _check_record(record, estimate, low, high, valid, draws):
    assert isinstance(record, dict)
    assert set(record) == {'estimate', 'low', 'high', 'valid', 'draws'}
    for key, expected in [('estimate', estimate), ('low', low), ('high', high)]:
        value = record[key]
        if expected is None:
            assert value is None
        else:
            assert isinstance(value, Real) and not isinstance(value, bool)
            assert value == pytest.approx(expected)
    for key, expected in [('valid', valid), ('draws', draws)]:
        assert isinstance(record[key], Integral)
        assert not isinstance(record[key], bool)
        assert record[key] == expected


def _check_result(result, macro_auroc, macro_auprc, auroc, auprc):
    assert isinstance(result, dict)
    assert set(result) == {'macro_auroc', 'macro_auprc', 'auroc', 'auprc'}
    _check_record(result['macro_auroc'], *macro_auroc)
    _check_record(result['macro_auprc'], *macro_auprc)
    for key, expected in [('auroc', auroc), ('auprc', auprc)]:
        assert isinstance(result[key], list)
        assert len(result[key]) == len(expected)
        for record, values in zip(result[key], expected, strict=True):
            _check_record(record, *values)


def _check_samples(samples, expected):
    actual = list(samples)
    assert len(actual) == len(expected)
    for indices, wanted in zip(actual, expected, strict=True):
        assert isinstance(indices, np.ndarray)
        assert indices.ndim == 1
        assert np.issubdtype(indices.dtype, np.integer)
        assert indices.tolist() == wanted


def test_c1_patient_order_and_reproducibility():
    """驗收標準 1：依首次出現順序分群，保留群內順序及重複抽樣。"""
    expected = [[0, 2, 3, 1], [1, 1, 3]]
    for ids in [['A', 'B', 'A', 'C'], ['Z', 'A', 'Z', 'M']]:
        _check_samples(patient_samples(ids, draws=2), expected)
        _check_samples(patient_samples(ids, draws=2), expected)


@pytest.mark.parametrize(
    'ids, draws, expected',
    [
        (['A'], 1, [[0]]),
        (['A', 'A', 'A'], 2, [[0, 1, 2], [0, 1, 2]]),
    ],
)
def test_c1_single_patient_samples(ids, draws, expected):
    """驗收標準 1：只有一位病人時，每輪依原始順序抽出全部影像。"""
    _check_samples(patient_samples(ids, draws=draws), expected)


def test_c1_default_draws():
    """驗收標準 1：預設抽樣 2,000 次且重複呼叫結果一致。"""
    ids = ['A', 'B', 'A', 'C']
    first = list(patient_samples(ids))
    second = list(patient_samples(ids))
    assert len(first) == len(second) == 2000
    _check_samples(first[:2], [[0, 2, 3, 1], [1, 1, 3]])
    for left, right in zip(first, second, strict=True):
        for indices in (left, right):
            assert isinstance(indices, np.ndarray)
            assert indices.ndim == 1
            assert np.issubdtype(indices.dtype, np.integer)
        np.testing.assert_array_equal(left, right)
    _check_samples(
        [first[2], first[999], first[1999]],
        [[0, 2, 3, 0, 2], [1, 1, 1], [3, 3, 0, 2]],
    )
    # 種子 42 的獨立固定摘要，每個索引一個位元組，輪次間以 255 分隔。
    encoded = bytes([255]).join(bytes(indices.tolist()) for indices in first)
    assert sha256(encoded).hexdigest() == (
        'd4644b40673dcd165cf536e381ef5e42c862fe5c71542af68fb6a242c38d6647'
    )


@pytest.mark.parametrize('ids, draws', [([], 2), (['A', 'B'], 0)])
def test_c1_invalid_sampling_inputs(ids, draws):
    """驗收標準 1：空病人序列或零次抽樣拋出 ValueError。"""
    with pytest.raises(ValueError):
        list(patient_samples(ids, draws=draws))


@pytest.mark.parametrize('draws', [-1, 1.5])
def test_c1_reject_invalid_draw_counts(draws):
    """驗收標準 1：拒絕負數及非整數抽樣次數。"""
    with pytest.raises((TypeError, ValueError)):
        list(patient_samples(['A', 'B'], draws=draws))


@pytest.mark.parametrize('ids', [[['A', 'B'], ['C', 'D']], ['A', 123]])
def test_c1_reject_invalid_patient_ids(ids):
    """驗收標準 1：拒絕二維病人序列及非字串識別值。"""
    with pytest.raises((TypeError, ValueError)):
        list(patient_samples(ids, draws=2))


@pytest.mark.parametrize('paired, expected', [(False, 1.0), (True, 0.0)])
def test_c2_perfect_scores_and_identical_reference(paired, expected):
    """驗收標準 2：完美分數的各項指標為 1，相同版本的配對差為 0。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    kwargs = {'reference': scores.copy()} if paired else {}
    result = intervals(targets, scores, ids, draws=4, **kwargs)
    record = (expected, expected, expected, 4, 4)
    _check_result(result, record, record, [record], [record])


def test_c2_default_interval_draws():
    """驗收標準 2：完美分數在預設 2,000 輪皆有效。"""
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    result = intervals(targets, scores, ['A', 'A', 'B', 'B'])
    record = (1.0, 1.0, 1.0, 2000, 2000)
    _check_result(result, record, record, [record], [record])


def test_c2_default_interval_draws_with_invalid_resamples():
    """驗收標準 2：預設 2,000 輪中只計入同時抽到正負標籤的有效輪次。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    result = intervals(targets, scores, ['A', 'B'])
    # 獨立核算種子 42 的前 2,000 輪，AB 或 BA 共出現 998 次。
    record = (1.0, 1.0, 1.0, 998, 2000)
    _check_result(result, record, record, [record], [record])


def test_c2_single_patient_intervals():
    """驗收標準 2：單一病人具有正負影像時，四項指標均可計算。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    result = intervals(targets, scores, ['A', 'A'], draws=1)
    record = (1.0, 1.0, 1.0, 1, 1)
    _check_result(result, record, record, [record], [record])


@pytest.mark.parametrize('draws, first_valid', [(3, 3), (5, 4)])
def test_c3_patient_draws_and_column_validity(draws, first_valid):
    """驗收標準 3：單一標籤只使該欄及 macro 當輪無效，不補抽。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    expected_samples = [
        [0, 1, 2, 3],
        [2, 3, 0, 1],
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        [0, 1, 0, 1],
    ]
    _check_samples(patient_samples(ids, draws=draws), expected_samples[:draws])
    result = intervals(targets, targets.astype(float), ids, draws=draws)
    first = (1.0, 1.0, 1.0, first_valid, draws)
    second = (1.0, 1.0, 1.0, draws, draws)
    _check_result(result, first, first, [first, second], [first, second])


def test_c3_zero_valid_draws():
    """驗收標準 3：零有效輪的欄位及 macro 上下界為 None，其他欄照常計算。"""
    ids = ['A', 'B', 'C', 'D', 'E']
    targets = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [0, 1]])
    _check_samples(patient_samples(ids, draws=1), [[0, 3, 3, 2, 2]])
    result = intervals(targets, targets.astype(float), ids, draws=1)
    invalid = (1.0, None, None, 0, 1)
    valid = (1.0, 1.0, 1.0, 1, 1)
    _check_result(result, invalid, invalid, [invalid, valid], [invalid, valid])


def test_c3_paired_zero_valid_draws():
    """驗收標準 3：配對零有效輪仍保留全資料差值點估計，上下界均為 None。"""
    ids = ['A', 'B', 'C', 'D', 'E']
    targets = np.array([[0], [1], [0], [0], [0]])
    scores = np.array([[0.1], [0.9], [0.2], [0.3], [0.4]])
    result = intervals(targets, scores, ids, reference=scores.copy(), draws=1)
    record = (0.0, None, None, 0, 1)
    _check_result(result, record, record, [record], [record])


def test_c3_all_positive_resample_is_invalid():
    """驗收標準 3：全陽重抽使兩項逐類及 macro 指標當輪無效。"""
    ids = ['A', 'B', 'C']
    targets = np.array([[1], [0], [1]])
    scores = np.array([[0.9], [0.1], [0.8]])
    _check_samples(patient_samples(ids, draws=3), [[0, 2, 1], [1, 1, 2], [0, 2, 0]])
    result = intervals(targets, scores, ids, draws=3)
    record = (1.0, 1.0, 1.0, 2, 3)
    _check_result(result, record, record, [record], [record])


def test_c3_macro_equal_weight_and_column_order():
    """驗收標準 3：逐欄結果保留欄序，macro 等權平均且排除無效輪。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    scores = np.array([[0.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
    result = intervals(targets, scores, ids, draws=5)
    perfect = (1.0, 1.0, 1.0, 4, 5)
    reversed_roc = (0.0, 0.0, 0.0, 5, 5)
    reversed_ap = (0.5, 0.5, 0.5, 5, 5)
    _check_result(
        result,
        (0.5, 0.5, 0.5, 4, 5),
        (0.75, 0.75, 0.75, 4, 5),
        [perfect, reversed_roc],
        [perfect, reversed_ap],
    )


def test_c3_macro_percentiles_use_per_draw_means():
    """驗收標準 3：先逐輪等權平均再取百分位，保留兩欄反向變動的影響。"""
    targets = np.array([[0, 1], [1, 0], [0, 1]])
    scores = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])
    result = intervals(targets, scores, ['A', 'B', 'C'], draws=2)
    # 兩輪 AUROC 分別為 (1/2, 1/2)、(0, 1)。
    # 兩輪 AP 分別為 (1/2, 5/6)、(2/3, 1)。
    _check_result(
        result,
        (0.5, 0.5, 0.5, 2, 2),
        (2 / 3, 161 / 240, 199 / 240, 2, 2),
        [(0.5, 0.0125, 0.4875, 2, 2), (0.5, 0.5125, 0.9875, 2, 2)],
        [(0.5, 121 / 240, 159 / 240, 2, 2), (5 / 6, 201 / 240, 239 / 240, 2, 2)],
    )


def test_c3_macro_equal_weight_with_unequal_positive_counts():
    """驗收標準 3：陽性數不同且表現不同的兩欄仍等權計算 macro。"""
    targets = np.array([[0, 1], [1, 0], [0, 1]])
    scores = np.array([[0.1, 0.1], [0.9, 0.9], [0.1, 0.1]])
    result = intervals(targets, scores, ['A', 'B', 'C'], draws=1)
    perfect = (1.0, 1.0, 1.0, 1, 1)
    reversed_roc = (0.0, 0.0, 0.0, 1, 1)
    reversed_ap = (2 / 3, 2 / 3, 2 / 3, 1, 1)
    _check_result(
        result,
        (0.5, 0.5, 0.5, 1, 1),
        (5 / 6, 5 / 6, 5 / 6, 1, 1),
        [perfect, reversed_roc],
        [perfect, reversed_ap],
    )


def test_c4_paired_identical_variable_scores():
    """驗收標準 4：分數隨重抽變動時，相同版本共用抽樣的差值區間仍為零。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.8], [0.2]])
    result = intervals(targets, scores, ids, reference=scores.copy(), draws=8)
    zero = (0.0, 0.0, 0.0, 8, 8)
    _check_result(result, zero, zero, [zero], [zero])


def test_c4_paired_variable_difference_percentiles():
    """驗收標準 4：配對區間取逐輪差值的線性內插百分位。"""
    targets = np.array([[0], [1], [0]])
    scores = np.array([[0.1], [0.5], [0.9]])
    reference = np.array([[0.9], [0.5], [0.1]])
    result = intervals(targets, scores, ['A', 'B', 'C'], reference=reference, draws=2)
    # 兩輪 AUROC 差為 0、-1，AP 差為 0、-1/3。
    roc = (0.0, -0.975, -0.025, 2, 2)
    ap = (0.0, -13 / 40, -1 / 120, 2, 2)
    _check_result(result, roc, ap, [roc], [ap])


def test_c4_paired_multicolumn_differences_and_validity():
    """驗收標準 4：配對差值依欄序計算，macro 等權平均並保留各自有效輪數。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    scores = targets.astype(float)
    reference = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [0.0, 1.0]])
    result = intervals(targets, scores, ids, reference=reference, draws=5)
    _check_result(
        result,
        (0.5, 0.5, 0.5, 4, 5),
        (0.25, 0.25, 0.25, 4, 5),
        [(1.0, 1.0, 1.0, 4, 5), (0.0, 0.0, 0.0, 5, 5)],
        [(0.5, 0.5, 0.5, 4, 5), (0.0, 0.0, 0.0, 5, 5)],
    )


def test_c4_unpaired_linear_percentiles():
    """驗收標準 4：單版點估取全資料，八輪區間使用線性內插百分位。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.8], [0.2]])
    result = intervals(targets, scores, ids, draws=8)
    roc = (0.75, 0.0, 0.95625, 8, 8)
    # 四輪混合群的 AP 為 5/6，一輪 AA 為 1，三輪 BB 為 1/2。
    ap = (5 / 6, 0.5, 233 / 240, 8, 8)
    _check_result(result, roc, ap, [roc], [ap])


@pytest.mark.parametrize('swap, roc_diff, ap_diff', [(False, 1.0, 0.5), (True, -1.0, -0.5)])
def test_c5_paired_difference_direction_and_validity(swap, roc_diff, ap_diff):
    """驗收標準 5：以 scores 減 reference，交換版本後差值反號，五輪中四輪有效。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    reference = np.array([[0.9], [0.1]])
    if swap:
        scores, reference = reference, scores
    result = intervals(targets, scores, ['A', 'B'], reference=reference, draws=5)
    roc = (roc_diff, roc_diff, roc_diff, 4, 5)
    ap = (ap_diff, ap_diff, ap_diff, 4, 5)
    _check_result(result, roc, ap, [roc], [ap])


@pytest.mark.parametrize(
    'case',
    ['patient_length', 'reference_rows', 'reference_columns', 'zero_draws',
     'constant_zero', 'constant_one', 'patient_length_long',
     'reference_rows_long', 'reference_columns_long'],
)
def test_c6_invalid_interval_inputs(case):
    """驗收標準 6：病人數、參考形狀、抽樣次數或全資料標籤欄不合法時拋出 ValueError。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    scores = np.array([[0.1, 0.2], [0.2, 0.8], [0.8, 0.1], [0.9, 0.9]])
    reference = None
    draws = 5
    if case == 'patient_length':
        ids = ids[:-1]
    elif case == 'reference_rows':
        reference = scores[:-1].copy()
    elif case == 'reference_columns':
        reference = scores[:, :1].copy()
    elif case == 'zero_draws':
        draws = 0
    elif case == 'constant_zero':
        targets[:, 1] = 0
    elif case == 'constant_one':
        targets[:, 1] = 1
    elif case == 'patient_length_long':
        ids = ids + ['C']
    elif case == 'reference_rows_long':
        reference = np.vstack([scores, scores[:1]])
    elif case == 'reference_columns_long':
        reference = np.column_stack([scores, scores[:, 0]])
    with pytest.raises(ValueError):
        intervals(targets, scores, ids, reference=reference, draws=draws)


@pytest.mark.parametrize('draws', [-1, 1.5])
def test_c6_reject_invalid_draw_counts(draws):
    """驗收標準 6：區間計算拒絕負數及非整數抽樣次數。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    with pytest.raises((TypeError, ValueError)):
        intervals(targets, scores, ['A', 'B'], draws=draws)


@pytest.mark.parametrize('ids', [[['A', 'B'], ['C', 'D']], ['A', 123]])
def test_c6_reject_invalid_patient_ids(ids):
    """驗收標準 6：區間計算拒絕二維病人序列及非字串識別值。"""
    rows = len(ids)
    targets = np.array([[0], [1], [0], [1]])[:rows]
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])[:rows]
    with pytest.raises((TypeError, ValueError)):
        intervals(targets, scores, ids, draws=2)


def test_c6_reject_two_dimensional_patient_ids_with_matching_length():
    """驗收標準 6：二維病人序列即使外層長度及元素總數均符合影像列數仍須拒絕。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    ids = [['A'], ['B']]
    with pytest.raises((TypeError, ValueError)):
        intervals(targets, scores, ids, draws=2)


@pytest.mark.parametrize('field', ['scores', 'reference'])
@pytest.mark.parametrize('invalid', [-0.01, 1.01, np.nan, np.inf, -np.inf])
def test_c6_invalid_probabilities(field, invalid):
    """驗收標準 6：scores 與 reference 均須為有限且介於 0 和 1 的機率。"""
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    reference = scores.copy() if field == 'reference' else None
    if field == 'scores':
        scores[0, 0] = invalid
    else:
        reference[0, 0] = invalid
    with pytest.raises(ValueError):
        intervals(targets, scores, ['A', 'A', 'B', 'B'], reference=reference, draws=2)


@pytest.mark.parametrize('invalid', [-1, 2, 0.5, np.nan, np.inf, -np.inf])
def test_c6_nonbinary_targets(invalid):
    """驗收標準 6：拒絕含非二元值的標籤矩陣。"""
    targets = np.array([[0.0], [1.0], [0.0], [1.0]])
    targets[0, 0] = invalid
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    with pytest.raises(ValueError):
        intervals(targets, scores, ['A', 'A', 'B', 'B'], draws=2)


@pytest.mark.parametrize(
    'case',
    ['one_dimensional', 'targets_1d', 'scores_1d', 'reference_1d',
     'empty_rows', 'empty_columns', 'scores_rows_short', 'scores_rows_long',
     'scores_columns_short', 'scores_columns_long'],
)
def test_c6_invalid_matrix_dimensions_and_shapes(case):
    """驗收標準 6：沿用 T04 的非空二維矩陣及等形狀限制。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    scores = np.array([[0.1, 0.2], [0.2, 0.8], [0.8, 0.1], [0.9, 0.9]])
    reference = None
    if case == 'one_dimensional':
        targets = targets[:, 0]
        scores = scores[:, 0]
    elif case == 'targets_1d':
        targets = targets[:, 0]
        scores = scores[:, :1]
    elif case == 'scores_1d':
        targets = targets[:, :1]
        scores = scores[:, 0]
    elif case == 'reference_1d':
        targets = targets[:, :1]
        scores = scores[:, :1]
        reference = scores[:, 0].copy()
    elif case == 'empty_rows':
        targets = targets[:0]
        scores = scores[:0]
        ids = []
    elif case == 'empty_columns':
        targets = targets[:, :0]
        scores = scores[:, :0]
    elif case == 'scores_rows_short':
        scores = scores[:-1]
    elif case == 'scores_rows_long':
        scores = np.vstack([scores, scores[:1]])
    elif case == 'scores_columns_short':
        scores = scores[:, :1]
    elif case == 'scores_columns_long':
        scores = np.column_stack([scores, scores[:, 0]])
    with pytest.raises(ValueError):
        intervals(targets, scores, ids, reference=reference, draws=2)


def test_c6_reference_probability_endpoints():
    """驗收標準 6：reference 接受合法機率端點 0 和 1。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    reference = np.array([[0.0], [1.0]])
    result = intervals(targets, scores, ['A', 'B'], reference=reference, draws=5)
    zero = (0.0, 0.0, 0.0, 4, 5)
    _check_result(result, zero, zero, [zero], [zero])


@pytest.mark.parametrize('paired', [False, True])
def test_c3_second_column_invalidates_macro(paired):
    """驗收標準 3：第五輪僅第二欄失效時，第一欄仍有效，兩個 macro 均排除該輪。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    scores = targets.astype(float)
    reference = None
    if paired:
        reference = np.array([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    result = intervals(targets, scores, ids, reference=reference, draws=5)
    if paired:
        zero = (0.0, 0.0, 0.0, 5, 5)
        _check_result(
            result,
            (0.5, 0.5, 0.5, 4, 5),
            (0.25, 0.25, 0.25, 4, 5),
            [zero, (1.0, 1.0, 1.0, 4, 5)],
            [zero, (0.5, 0.5, 0.5, 4, 5)],
        )
    else:
        first = (1.0, 1.0, 1.0, 5, 5)
        second = (1.0, 1.0, 1.0, 4, 5)
        _check_result(result, second, second, [first, second], [first, second])


@pytest.mark.parametrize('invalid_column', [1, 2])
@pytest.mark.parametrize('paired', [False, True])
def test_c3_nonfirst_invalid_column_preserves_other_intervals(invalid_column, paired):
    """驗收標準 3：中間或末欄失效時，逐欄保留各自區間，macro 只使用全欄有效輪。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 1]])
    scores = np.array([
        [0.1, 0.0, 1.0],
        [0.9, 0.0, 0.0],
        [0.8, 1.0, 1.0],
        [0.2, 1.0, 0.0],
    ])
    order = [0, 1, 2] if invalid_column == 1 else [0, 2, 1]
    targets = targets[:, order]
    scores = scores[:, order]
    reference = targets.astype(float) if paired else None
    result = intervals(targets, scores, ids, reference=reference, draws=8)
    # 四輪混合病人、一輪 AA、三輪 BB。病人間標籤不同的欄位只在混合輪有效。
    # 第一欄的 AUROC 分別為 3/4、1、0，AP 分別為 5/6、1、1/2。
    if paired:
        roc = [
            (-0.25, -1.0, -0.04375, 8, 8),
            (0.0, 0.0, 0.0, 4, 8),
            (-1.0, -1.0, -1.0, 8, 8),
        ]
        ap = [
            (-1 / 6, -0.5, -7 / 240, 8, 8),
            (0.0, 0.0, 0.0, 4, 8),
            (-0.5, -0.5, -0.5, 8, 8),
        ]
        macro_roc = (-5 / 12, -5 / 12, -5 / 12, 4, 8)
        macro_ap = (-2 / 9, -2 / 9, -2 / 9, 4, 8)
    else:
        roc = [
            (0.75, 0.0, 0.95625, 8, 8),
            (1.0, 1.0, 1.0, 4, 8),
            (0.0, 0.0, 0.0, 8, 8),
        ]
        ap = [
            (5 / 6, 0.5, 233 / 240, 8, 8),
            (1.0, 1.0, 1.0, 4, 8),
            (0.5, 0.5, 0.5, 8, 8),
        ]
        macro_roc = (7 / 12, 7 / 12, 7 / 12, 4, 8)
        macro_ap = (7 / 9, 7 / 9, 7 / 9, 4, 8)
    _check_result(
        result,
        macro_roc,
        macro_ap,
        [roc[i] for i in order],
        [ap[i] for i in order],
    )


@pytest.mark.parametrize('invalid_column', [1, 2])
@pytest.mark.parametrize('paired', [False, True])
def test_c3_nonfirst_column_zero_valid_draws(invalid_column, paired):
    """驗收標準 3：中間或末欄零有效輪時，僅該欄及 macro 的上下界為 None。"""
    ids = ['A', 'B', 'C', 'D', 'E']
    targets = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [1, 0, 0],
        [0, 0, 1],
        [1, 0, 0],
    ])
    order = [0, 1, 2] if invalid_column == 1 else [0, 2, 1]
    targets = targets[:, order]
    scores = targets.astype(float)
    reference = scores.copy() if paired else None
    # 首輪索引為 [0, 3, 3, 2, 2]，未抽到唯一帶有該欄陽性標籤的病人 B。
    result = intervals(targets, scores, ids, reference=reference, draws=1)
    value = 0.0 if paired else 1.0
    valid = (value, value, value, 1, 1)
    invalid = (value, None, None, 0, 1)
    columns = [valid, valid, valid]
    columns[invalid_column] = invalid
    _check_result(result, invalid, invalid, columns, columns)


def test_c4_paired_distinct_scores_same_variable_ranking():
    """驗收標準 4：兩版分數不同但排名相同，指標隨重抽波動時逐輪配對差仍為零。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.8], [0.2]])
    reference = np.array([[0.05], [0.95], [0.85], [0.15]])
    roc = (0.75, 0.0, 0.95625, 8, 8)
    ap = (5 / 6, 0.5, 233 / 240, 8, 8)
    for version in (scores, reference):
        single = intervals(targets, version, ids, draws=8)
        _check_result(single, roc, ap, [roc], [ap])
    result = intervals(targets, scores, ids, reference=reference, draws=8)
    zero = (0.0, 0.0, 0.0, 8, 8)
    _check_result(result, zero, zero, [zero], [zero])


@pytest.mark.parametrize('column', [0, 1, 2])
@pytest.mark.parametrize('constant', [0, 1])
@pytest.mark.parametrize('paired', [False, True])
def test_c6_reject_constant_middle_or_last_target_column(column, constant, paired):
    """驗收標準 6：全資料的中間或末欄只有單一標籤時，單版及配對皆拋出 ValueError。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 0]])
    scores = np.array([
        [0.1, 0.2, 0.9],
        [0.9, 0.3, 0.1],
        [0.2, 0.8, 0.7],
        [0.8, 0.7, 0.3],
    ])
    targets[:, column] = constant
    reference = 1.0 - scores if paired else None
    with pytest.raises(ValueError):
        intervals(targets, scores, ids, reference=reference, draws=5)


def test_c6_reject_two_dimensional_ids_matching_flattened_length_only():
    """驗收標準 6：二維病人序列攤平後雖符合四列影像，外層長度不同仍須拒絕。"""
    ids = [['A', 'B'], ['C', 'D']]
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    with pytest.raises((TypeError, ValueError)):
        intervals(targets, scores, ids, draws=2)


def test_c1_patient_samples_yields_each_draw():
    """驗收標準 1：直接逐輪取得抽樣索引，指定輪數結束後停止。"""
    samples = patient_samples(['Z', 'A', 'Z', 'M'], draws=2)
    _check_samples([next(samples)], [[0, 2, 3, 1]])
    _check_samples([next(samples)], [[1, 1, 3]])
    with pytest.raises(StopIteration):
        next(samples)


def test_c3_intervals_preserve_first_patient_order():
    """驗收標準 3：區間依病人首次出現順序抽樣，兩輪均有效。"""
    targets = np.array([[0], [1], [0]])
    scores = np.array([[0.1], [0.5], [0.9]])
    result = intervals(targets, scores, ['Z', 'A', 'M'], draws=2)
    roc = (0.5, 0.0125, 0.4875, 2, 2)
    ap = (0.5, 121 / 240, 53 / 80, 2, 2)
    _check_result(result, roc, ap, [roc], [ap])


@pytest.mark.parametrize('paired', [False, True])
def test_c4_interleaved_patients_asymmetric_intervals(paired):
    """驗收標準 4：交錯病人依首次出現順序整群重抽，核對單版及配對的逐欄與 macro 區間。"""
    ids = ['Z', 'A', 'Z', 'M', 'A']
    targets = np.array([[0, 1], [1, 0], [1, 1], [0, 0], [1, 0]])
    scores = np.array([
        [0.17, 0.52], [0.61, 0.38], [0.84, 0.21], [0.73, 0.66], [0.32, 0.13],
    ])
    reference = None
    if paired:
        reference = np.array([
            [0.51, 0.32], [0.26, 0.81], [0.65, 0.95], [0.11, 0.19], [0.94, 0.74],
        ])
    result = intervals(targets, scores, ids, reference=reference, draws=3)
    # 固定三輪為 ZMA、AAM、ZMZ。第二輪僅第二欄及 macro 無效。
    # 獨立以正負樣本配對計算 AUROC，以各陽性分數門檻的 precision 平均計算 AP。
    if paired:
        # 第一欄三輪 AUROC 差為 -1/6、-1、0，AP 差為 -1/9、-4/15、0。
        # 第二欄有效輪 AUROC 差為 -1/6、-1，AP 差為 -1/4、-4/15。
        _check_result(
            result,
            (-1 / 6, -59 / 120, -7 / 40, 2, 3),
            (-13 / 72, -287 / 1600, -1937 / 14400, 2, 3),
            [(-1 / 6, -23 / 24, -1 / 120, 3, 3), (-1 / 6, -47 / 48, -3 / 16, 2, 3)],
            [(-1 / 9, -233 / 900, -1 / 180, 3, 3), (-1 / 4, -213 / 800, -601 / 2400, 2, 3)],
        )
    else:
        # 第一欄三輪 AUROC 為 2/3、0、1，AP 為 29/36、11/15、1。
        # 第二欄有效輪 AUROC 為 1/2、0，AP 為 1/2、11/15。
        _check_result(
            result,
            (7 / 12, 241 / 480, 93 / 160, 2, 3),
            (47 / 72, 1053 / 1600, 12403 / 14400, 2, 3),
            [(2 / 3, 1 / 30, 59 / 60, 3, 3), (0.5, 1 / 80, 39 / 80, 2, 3)],
            [(29 / 36, 2653 / 3600, 713 / 720, 3, 3), (0.5, 607 / 1200, 291 / 400, 2, 3)],
        )


@pytest.mark.parametrize('constant', [0, 1])
@pytest.mark.parametrize('paired', [False, True])
def test_c6_reject_only_constant_target_column(constant, paired):
    """驗收標準 6：唯一標籤欄全為零或全為一時，單版及配對均拒絕。"""
    targets = np.full((4, 1), constant, dtype=int)
    scores = np.array([[0.1], [0.9], [0.2], [0.8]])
    reference = 1.0 - scores if paired else None
    with pytest.raises(ValueError):
        intervals(targets, scores, ['Z', 'A', 'Z', 'M'], reference=reference, draws=3)


@pytest.mark.parametrize('ids', [['Z', 'A', 'Z'], ['Z', 'A', 'Z', 'M', 'A']])
@pytest.mark.parametrize('paired', [False, True])
def test_c6_single_column_patient_length_mismatch(ids, paired):
    """驗收標準 6：單欄影像的病人序列過短或過長時，單版及配對均拒絕。"""
    targets = np.array([[0], [1], [1], [0]])
    scores = np.array([[0.17], [0.61], [0.84], [0.73]])
    reference = 1.0 - scores if paired else None
    with pytest.raises(ValueError):
        intervals(targets, scores, ids, reference=reference, draws=3)


@pytest.mark.parametrize('column', [0, 1, 2])
@pytest.mark.parametrize('field', ['single_scores', 'paired_scores', 'reference'])
@pytest.mark.parametrize('invalid', [-0.01, 1.01, np.nan, np.inf, -np.inf])
def test_c6_invalid_probability_in_each_column(column, field, invalid):
    """驗收標準 6：單版與配對均逐欄拒絕非有限或超出機率範圍的分數。"""
    targets = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 0]])
    scores = np.array([
        [0.17, 0.52, 0.93], [0.61, 0.38, 0.14],
        [0.84, 0.21, 0.76], [0.73, 0.66, 0.35],
    ])
    reference = None if field == 'single_scores' else 1.0 - scores
    if field == 'reference':
        reference[2, column] = invalid
    else:
        scores[2, column] = invalid
    with pytest.raises(ValueError):
        intervals(targets, scores, ['Z', 'A', 'Z', 'M'], reference=reference, draws=3)
