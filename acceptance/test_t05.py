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


@pytest.mark.parametrize('ids, draws', [([], 2), (['A', 'B'], 0)])
def test_c1_invalid_sampling_inputs(ids, draws):
    """驗收標準 1：空病人序列或零次抽樣拋出 ValueError。"""
    with pytest.raises(ValueError):
        list(patient_samples(ids, draws=draws))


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


def test_c4_paired_identical_variable_scores():
    """驗收標準 4：分數隨重抽變動時，相同版本共用抽樣的差值區間仍為零。"""
    ids = ['A', 'A', 'B', 'B']
    targets = np.array([[0], [1], [0], [1]])
    scores = np.array([[0.1], [0.9], [0.8], [0.2]])
    result = intervals(targets, scores, ids, reference=scores.copy(), draws=8)
    zero = (0.0, 0.0, 0.0, 8, 8)
    _check_result(result, zero, zero, [zero], [zero])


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


def test_c5_paired_difference_direction_and_validity():
    """驗收標準 5：以 scores 減 reference，五輪中四輪有效，兩項差值分別為 1 和 0.5。"""
    targets = np.array([[0], [1]])
    scores = np.array([[0.1], [0.9]])
    reference = np.array([[0.9], [0.1]])
    result = intervals(targets, scores, ['A', 'B'], reference=reference, draws=5)
    roc = (1.0, 1.0, 1.0, 4, 5)
    ap = (0.5, 0.5, 0.5, 4, 5)
    _check_result(result, roc, ap, [roc], [ap])


@pytest.mark.parametrize(
    'case',
    ['patient_length', 'reference_rows', 'reference_columns', 'zero_draws',
     'constant_zero', 'constant_one'],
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
    with pytest.raises(ValueError):
        intervals(targets, scores, ids, reference=reference, draws=draws)
