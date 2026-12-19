from numbers import Integral, Real

import numpy as np
import pytest

from chestxraylab.audit import tube_recall, view_baseline


def _assert_interval(actual, expected):
    assert isinstance(actual, list)
    assert len(actual) == 2
    for value, target in zip(actual, expected):
        if target is None:
            assert value is None
        else:
            assert isinstance(value, Real) and not isinstance(value, bool)
            assert value == pytest.approx(target)


def _assert_count(actual, expected):
    assert isinstance(actual, Integral) and not isinstance(actual, bool)
    assert actual == expected


def _assert_estimate(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert isinstance(actual, Real) and not isinstance(actual, bool)
        assert actual == pytest.approx(expected)


def _assert_group(group, *, images, patients, tp, fn, recall, interval, valid):
    assert isinstance(group, dict)
    _assert_count(group['images'], images)
    _assert_count(group['patients'], patients)
    _assert_count(group['tp'], tp)
    _assert_count(group['fn'], fn)
    _assert_estimate(group['recall'], recall)
    assert group['auroc'] is None
    _assert_interval(group['recall_interval'], interval)
    _assert_count(group['valid'], valid)


def test_c1_tube_recall_at_threshold_and_unannotated():
    """驗收標準 1：依固定閾值分群統計，排除未標影像並說明無陰性。"""
    result = tube_recall(
        [0.8, 0.5, 0.3, 0.4, 0.9],
        [1, 1, 0, 0, None],
        ['a', 'b', 'a', 'b', 'c'],
        threshold=0.5,
        draws=5,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=2, patients=2, tp=2, fn=0,
        recall=1, interval=[1, 1], valid=5,
    )
    _assert_group(
        result['no_tube'], images=2, patients=2, tp=0, fn=2,
        recall=0, interval=[0, 0], valid=5,
    )
    _assert_count(result['unannotated'], 1)
    _assert_estimate(result['difference'], 1)
    _assert_count(result['valid'], 5)
    _assert_interval(result['interval'], [1, 1])
    assert isinstance(result['auroc_reason'], str)
    assert '無陰性' in result['auroc_reason']


def test_c1_image_recall_and_distinct_patient_counts():
    """驗收標準 1：逐張計算召回率，同組重複病人只計一人。"""
    result = tube_recall(
        [0.8, 0.2, 0.9, 0.1], [1, 1, 1, 0],
        ['a', 'a', 'b', 'a'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    tube = result['tube']
    assert isinstance(tube, dict)
    _assert_count(tube['images'], 3)
    _assert_count(tube['patients'], 2)
    _assert_count(tube['tp'], 2)
    _assert_count(tube['fn'], 1)
    _assert_estimate(tube['recall'], 2 / 3)
    _assert_estimate(result['difference'], 2 / 3)
    _assert_count(result['no_tube']['patients'], 1)


def test_c2_single_tube_positive_with_empty_no_tube_group():
    """驗收標準 2：僅有一例有管陽性時，無管組與差值無法估計。"""
    result = tube_recall([0.8], [1], ['a'], threshold=0.5)
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=2000,
    )
    _assert_group(
        result['no_tube'], images=0, patients=0, tp=0, fn=0,
        recall=None, interval=[None, None], valid=0,
    )
    _assert_count(result['unannotated'], 0)
    assert result['difference'] is None
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])


@pytest.mark.parametrize('drain', [-1, 2, '1', 'unknown'])
def test_c2_invalid_drain_marker(drain):
    """驗收標準 2：無效胸管標記拋出 ValueError。"""
    with pytest.raises(ValueError):
        tube_recall([0.8], [drain], ['a'], threshold=0.5, draws=5)


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -float('inf'), -0.01, 1.01])
def test_c2_invalid_score(score):
    """驗收標準 2：非有限或超出機率範圍的分數拋出 ValueError。"""
    with pytest.raises(ValueError):
        tube_recall([score], [1], ['a'], threshold=0.5, draws=5)


def test_c2_scores_must_be_one_dimensional():
    """驗收標準 2：分數須為一維機率序列。"""
    with pytest.raises(ValueError):
        tube_recall([[0.8], [0.2]], [1, 0], ['a', 'b'], threshold=0.5, draws=5)


@pytest.mark.parametrize(
    ('scores', 'drains', 'patient_ids'),
    [
        ([0.8], [1, 0], ['a', 'b']),
        ([0.8, 0.2], [1], ['a', 'b']),
        ([0.8, 0.2], [1, 0], ['a']),
    ],
)
def test_c2_mismatched_input_lengths(scores, drains, patient_ids):
    """驗收標準 2：分數、標記與病人識別碼長度不合時拋出 ValueError。"""
    with pytest.raises(ValueError):
        tube_recall(scores, drains, patient_ids, threshold=0.5, draws=5)


@pytest.mark.parametrize('threshold', [-0.01, 1.01])
def test_c2_threshold_out_of_range(threshold):
    """驗收標準 2：閾值超出範圍時拋出 ValueError。"""
    with pytest.raises(ValueError):
        tube_recall([0.8], [1], ['a'], threshold=threshold, draws=5)


def test_c3_view_baseline_column_rates_and_query_order():
    """驗收標準 3：依訓練集拍攝方式逐欄計算陽性比例，保留查詢順序與重複項。"""
    result = view_baseline(
        ['PA', 'AP', 'PA'],
        [[1, 0], [0, 1], [0, 0]],
        ['AP', 'PA', 'AP'],
    )
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result, [[0, 1], [0.5, 0], [0, 1]])


def test_c3_unknown_requested_view():
    """驗收標準 3：查詢未知拍攝方式時拋出 ValueError。"""
    with pytest.raises(ValueError):
        view_baseline(['PA', 'AP'], [[1, 0], [0, 1]], ['PA', 'LAT'])


@pytest.mark.parametrize(('trained', 'requested'), [('PA', 'AP'), ('AP', 'PA')])
def test_c3_requested_view_absent_from_train(trained, requested):
    """驗收標準 3：查詢訓練集未出現的合法拍攝方式時拋出 ValueError。"""
    with pytest.raises(ValueError):
        view_baseline([trained], [[1, 0]], [requested])


def test_c3_unknown_training_view():
    """驗收標準 3：訓練資料只允許 PA 與 AP 拍攝方式。"""
    with pytest.raises(ValueError):
        view_baseline(['PA', 'LAT'], [[1, 0], [0, 1]], ['PA'])


def test_c4_shared_patient_bootstrap_and_linear_percentiles():
    """驗收標準 4：兩組共同重抽病人，以線性內插計算三組百分位區間。"""
    result = tube_recall(
        [0.8, 0.2, 0.1, 0.7], [1, 1, 0, 0],
        ['Z', 'A', 'Z', 'A'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.95], valid=5,
    )
    _assert_group(
        result['no_tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.05, 0.5], valid=5,
    )
    _assert_estimate(result['difference'], 0)
    _assert_count(result['valid'], 5)
    _assert_interval(result['interval'], [0, 0.9])


def test_c4_group_specific_valid_draws_without_replacement_draws():
    """驗收標準 4：各組獨立計算有效輪數，差值只採兩組皆非空的輪次且不補抽。"""
    result = tube_recall(
        [0.2, 0.8], [1, 0], ['Z', 'A'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=5,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=4,
    )
    _assert_estimate(result['difference'], -1)
    _assert_count(result['valid'], 4)
    _assert_interval(result['interval'], [-1, -1])


def test_c4_exclude_unannotated_before_patient_sampling():
    """驗收標準 4：先排除未標註病人，再共同重抽並計算區間。"""
    result = tube_recall(
        [0.9, 0.8, 0.2, 0.1, 0.7], [None, 1, 1, 0, 0],
        ['X', 'Z', 'A', 'Z', 'A'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 1)
    _assert_group(
        result['tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.95], valid=5,
    )
    _assert_group(
        result['no_tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.05, 0.5], valid=5,
    )
    _assert_estimate(result['difference'], 0)
    _assert_count(result['valid'], 5)
    _assert_interval(result['interval'], [0, 0.9])


def test_c4_all_unannotated():
    """驗收標準 4：全為未標註時兩組及差值皆無法估計，有效輪數皆為零。"""
    result = tube_recall(
        [0.8, 0.2], [None, None], ['Z', 'A'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 2)
    for name in ('tube', 'no_tube'):
        _assert_group(
            result[name], images=0, patients=0, tp=0, fn=0,
            recall=None, interval=[None, None], valid=0,
        )
    assert result['difference'] is None
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])


@pytest.mark.parametrize('draws', [0, -1, 1.5])
@pytest.mark.parametrize('drains', [[1, 0], [None, None]])
def test_c4_draws_must_be_positive_integer(draws, drains):
    """驗收標準 4：一般資料與全未標註資料的重抽次數均須為正整數。"""
    with pytest.raises(ValueError):
        tube_recall([0.8, 0.2], drains, ['Z', 'A'], threshold=0.5, draws=draws)
