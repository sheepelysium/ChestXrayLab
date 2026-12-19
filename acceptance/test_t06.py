from numbers import Integral, Real
from unittest.mock import Mock

import numpy as np
import pytest

from chestxraylab import audit, bootstrap
from chestxraylab.audit import tube_recall, view_baseline


def _monitor_patient_samples(monkeypatch, *, sample_indices=None):
    original = bootstrap.patient_samples
    if sample_indices is None:
        monitor = Mock(wraps=original)
    else:
        monitor = Mock(return_value=iter([np.asarray(sample_indices, dtype=np.intp)]))
    for name, value in tuple(vars(audit).items()):
        if value is original:
            monkeypatch.setattr(audit, name, monitor)
    monkeypatch.setattr(bootstrap, 'patient_samples', monitor)
    return monitor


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


def test_c1_non_default_threshold_includes_equal_score():
    """驗收標準 1：兩組均使用傳入的 0.6 閾值，等於閾值也算陽性。"""
    result = tube_recall(
        [0.59, 0.6, 0.61, 0.55], [1, 1, 0, 0],
        ['P1', 'P1', 'P1', 'P1'], threshold=0.6, draws=1,
    )
    assert isinstance(result, dict)
    for name in ('tube', 'no_tube'):
        _assert_group(
            result[name], images=2, patients=1, tp=1, fn=1,
            recall=0.5, interval=[0.5, 0.5], valid=1,
        )
    _assert_estimate(result['difference'], 0)
    _assert_count(result['valid'], 1)
    _assert_interval(result['interval'], [0, 0])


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
    assert isinstance(result['auroc_reason'], str)
    assert '無陰性' in result['auroc_reason']


def test_c2_empty_tube_preserves_no_tube_group():
    """驗收標準 2：有管組為空時仍保留無管組的逐張統計與有效區間。"""
    result = tube_recall(
        [0.5, 0.1, 0.9], [0, 0, None],
        ['P1', 'P1', 'P2'], threshold=0.5, draws=3,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=0, patients=0, tp=0, fn=0,
        recall=None, interval=[None, None], valid=0,
    )
    _assert_group(
        result['no_tube'], images=2, patients=1, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.5], valid=3,
    )
    _assert_count(result['unannotated'], 1)
    assert result['difference'] is None
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])
    assert isinstance(result['auroc_reason'], str)
    assert '無陰性' in result['auroc_reason']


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


def test_c2_scores_include_both_probability_endpoints():
    """驗收標準 2：合法機率包含 0 與 1，兩端分數均參與統計。"""
    result = tube_recall(
        [0, 0.001, 0.999, 1], [1, 1, 0, 0],
        ['P1', 'P1', 'P1', 'P1'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=2, patients=1, tp=0, fn=2,
        recall=0, interval=[0, 0], valid=5,
    )
    _assert_group(
        result['no_tube'], images=2, patients=1, tp=2, fn=0,
        recall=1, interval=[1, 1], valid=5,
    )
    _assert_estimate(result['difference'], -1)
    _assert_count(result['valid'], 5)
    _assert_interval(result['interval'], [-1, -1])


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


@pytest.mark.parametrize(
    ('threshold', 'tube_recall_expected', 'no_tube_recall_expected'),
    [(0, 1, 1), (1, 0, 1)],
)
def test_c2_threshold_includes_both_endpoints(
    threshold, tube_recall_expected, no_tube_recall_expected,
):
    """驗收標準 2：閾值可取 0 或 1，分數等於端點閾值仍算陽性。"""
    result = tube_recall(
        [0, 1], [1, 0], ['P1', 'P1'], threshold=threshold, draws=5,
    )
    assert isinstance(result, dict)
    assert isinstance(result['tube'], dict)
    assert isinstance(result['no_tube'], dict)
    _assert_estimate(result['tube']['recall'], tube_recall_expected)
    _assert_estimate(result['no_tube']['recall'], no_tube_recall_expected)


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


def test_c3_ap_only_training_uses_all_rows():
    """驗收標準 3：僅以 AP 訓練時，逐欄統計全部影像並保留重複查詢。"""
    result = view_baseline(
        ['AP', 'AP', 'AP'], [[1, 0], [0, 1], [0, 1]], ['AP', 'AP'],
    )
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[1 / 3, 2 / 3], [1 / 3, 2 / 3]])


def test_c3_single_column_single_query_keeps_matrix_shape():
    """驗收標準 3：單欄標籤與單筆查詢仍回傳二維分數。"""
    result = view_baseline(['PA', 'PA'], [[1], [0]], ['PA'])
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape == (1, 1)
    np.testing.assert_array_equal(result, [[0.5]])


def test_c3_unknown_requested_view():
    """驗收標準 3：查詢未知拍攝方式時拋出 ValueError。"""
    with pytest.raises(ValueError):
        view_baseline(['PA', 'AP'], [[1, 0], [0, 1]], ['PA', 'LAT'])


@pytest.mark.parametrize('views', [['pa'], ['ap'], ['PA', 'pa']])
def test_c3_reject_lowercase_query_views(views):
    """驗收標準 3：兩種拍攝方式均有訓練資料時，仍拒絕查詢中的小寫值。"""
    with pytest.raises(ValueError):
        view_baseline(['PA', 'AP'], [[1, 0], [0, 1]], views)


@pytest.mark.parametrize(('trained', 'requested'), [('PA', 'AP'), ('AP', 'PA')])
def test_c3_requested_view_absent_from_train(trained, requested):
    """驗收標準 3：查詢訓練集未出現的合法拍攝方式時拋出 ValueError。"""
    with pytest.raises(ValueError) as error:
        view_baseline([trained], [[1, 0]], [requested])
    assert 'empty train_targets' not in str(error.value)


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


def test_c4_bootstrap_weights_every_image_within_patient():
    """驗收標準 4：病人影像張數不同時，每輪召回率仍以影像為分母。"""
    # T05 前兩輪為 ACB、BBC，有管組召回率依序為 2/3、0。
    result = tube_recall(
        [0.9, 0.8, 0.1, 0.2], [1, 1, 1, 0],
        ['A', 'A', 'B', 'C'], threshold=0.5, draws=2,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=3, patients=2, tp=2, fn=1,
        recall=2 / 3, interval=[1 / 60, 0.65], valid=2,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=2,
    )
    _assert_estimate(result['difference'], 2 / 3)
    _assert_count(result['valid'], 2)
    _assert_interval(result['interval'], [1 / 60, 0.65])


def test_c4_bootstrap_preserves_repeated_patient_multiplicity():
    """驗收標準 4：同組另有其他病人時，重複抽中的病人須按次數計入。"""
    # ACB 的有管組為 B、C，BBC 的有管組為 B、B、C。
    # C 同時有一張無管影像，兩輪差值分別為 1/2、2/3。
    result = tube_recall(
        [0.1, 0.9, 0.2, 0.3], [0, 1, 1, 0],
        ['A', 'B', 'C', 'C'], threshold=0.5, draws=2,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[121 / 240, 159 / 240], valid=2,
    )
    _assert_group(
        result['no_tube'], images=2, patients=2, tp=0, fn=2,
        recall=0, interval=[0, 0], valid=2,
    )
    _assert_estimate(result['difference'], 0.5)
    _assert_count(result['valid'], 2)
    _assert_interval(result['interval'], [121 / 240, 159 / 240])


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


def test_c4_partially_overlapping_groups_share_one_patient_sample(monkeypatch):
    """驗收標準 4：病人部分重疊時，排除未標後只共同重抽一次並配對計算差值。"""
    monitor = _monitor_patient_samples(monkeypatch)
    # ACB 的兩組召回率為 1/2、1/2，BBC 則為 0、2/3。
    # 兩輪配對差值為 0、-2/3。
    result = tube_recall(
        [0.8, 0.9, 0.1, 0.2, 0.7], [None, 1, 1, 0, 0],
        ['X', 'A', 'B', 'C', 'B'], threshold=0.5, draws=2,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['A', 'B', 'C', 'B']
    _assert_count(kwargs['draws'], 2)
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 1)
    _assert_group(
        result['tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.0125, 0.4875], valid=2,
    )
    _assert_group(
        result['no_tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[121 / 240, 159 / 240], valid=2,
    )
    _assert_estimate(result['difference'], 0)
    _assert_count(result['valid'], 2)
    _assert_interval(result['interval'], [-0.65, -1 / 60])


def test_c4_zero_valid_draws_preserve_original_estimates(monkeypatch):
    """驗收標準 4：原始兩組非空時，零有效重抽仍保留原始召回率與差值。"""
    monitor = _monitor_patient_samples(monkeypatch, sample_indices=[0, 0])
    result = tube_recall(
        [0.9, 0.2], [1, 0], ['P1', 'P2'], threshold=0.5, draws=1,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['P1', 'P2']
    _assert_count(kwargs['draws'], 1)
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=1,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[None, None], valid=0,
    )
    _assert_estimate(result['difference'], 1)
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])


def test_c4_disjoint_valid_draws_have_no_paired_difference(monkeypatch):
    """驗收標準 4：兩組各有一輪有效但輪次不重疊時，共同有效輪數為零且不補抽。"""
    monitor = _monitor_patient_samples(monkeypatch)
    monitor.return_value = iter([
        np.asarray([0, 0], dtype=np.intp),
        np.asarray([1, 1], dtype=np.intp),
    ])
    result = tube_recall(
        [0.9, 0.2], [1, 0], ['P1', 'P2'], threshold=0.5, draws=2,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['P1', 'P2']
    _assert_count(kwargs['draws'], 2)
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=1,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=1,
    )
    _assert_estimate(result['difference'], 1)
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])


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


def test_c4_mixed_annotations_preserve_labeled_images(monkeypatch):
    """驗收標準 4：同一病人有未標影像時，仍保留其已標影像參與共同重抽。"""
    monitor = _monitor_patient_samples(monkeypatch)
    result = tube_recall(
        [0.9, 0.2, 0.1, 0.99], [1, 0, None, None],
        ['P1', 'P1', 'P1', 'P2'], threshold=0.5, draws=10,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['P1', 'P1']
    _assert_count(kwargs['draws'], 10)
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 2)
    _assert_group(
        result['tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=10,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=10,
    )
    _assert_estimate(result['difference'], 1)
    _assert_count(result['valid'], 10)
    _assert_interval(result['interval'], [1, 1])


def test_c4_all_unannotated(monkeypatch):
    """驗收標準 4：全為未標註時兩組及差值皆無法估計，有效輪數皆為零。"""
    monitor = _monitor_patient_samples(monkeypatch)
    result = tube_recall(
        [0.1, 0.5, 0.9], [None, None, None],
        ['P1', 'P1', 'P2'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 3)
    for name in ('tube', 'no_tube'):
        _assert_group(
            result[name], images=0, patients=0, tp=0, fn=0,
            recall=None, interval=[None, None], valid=0,
        )
    assert result['difference'] is None
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])
    assert isinstance(result['auroc_reason'], str)
    assert '無陰性' in result['auroc_reason']
    monitor.assert_not_called()


@pytest.mark.parametrize('draws', [0, -1, 1.5])
@pytest.mark.parametrize('drains', [[1, 0], [None, None]])
def test_c4_draws_must_be_positive_integer(draws, drains, monkeypatch):
    """驗收標準 4：一般資料與全未標註資料的重抽次數均須為正整數。"""
    monitor = _monitor_patient_samples(monkeypatch)
    with pytest.raises(ValueError):
        tube_recall([0.8, 0.2], drains, ['Z', 'A'], threshold=0.5, draws=draws)
    if drains == [None, None]:
        monitor.assert_not_called()


def test_c1_no_tube_image_weighted_recall():
    """驗收標準 1：無管組依影像張數計算召回率，同一病人只計一次。"""
    result = tube_recall(
        [0.8, 0.2, 0.9, 0.1], [0, 0, 0, 1],
        ['a', 'a', 'b', 'a'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=5,
    )
    _assert_group(
        result['no_tube'], images=3, patients=2, tp=2, fn=1,
        recall=2 / 3, interval=[31 / 60, 2 / 3], valid=5,
    )
    _assert_count(result['unannotated'], 0)
    _assert_estimate(result['difference'], -2 / 3)
    _assert_interval(result['interval'], [-2 / 3, -31 / 60])
    _assert_count(result['valid'], 5)


@pytest.mark.parametrize(
    ('drains', 'patient_ids'),
    [
        ([1, 0], [101, 102]),
        ([1, None], ['101', 101]),
        ([None, None], [101, '102']),
    ],
)
def test_c2_reject_non_string_ids_before_filtering(drains, patient_ids):
    """驗收標準 2：所有病人識別碼都須為字串，未標影像亦須先驗證。"""
    with pytest.raises(ValueError):
        tube_recall(
            [0.9, 0.2], drains, patient_ids, threshold=0.5, draws=1,
        )


@pytest.mark.parametrize('invalid_score', [float('nan'), 1.01])
def test_c2_validate_unannotated_scores_before_filtering(invalid_score):
    """驗收標準 2：未標影像的分數也須為有限且合法的機率。"""
    with pytest.raises(ValueError):
        tube_recall(
            [0.8, invalid_score], [1, None], ['Z', 'A'],
            threshold=0.7, draws=1,
        )


@pytest.mark.parametrize(
    ('threshold', 'tube_tp', 'no_tube_tp', 'difference'),
    [(0, 3, 3, 0), (1, 1, 2, -1 / 3)],
)
def test_c2_endpoint_thresholds_with_ties_in_both_groups(
    threshold, tube_tp, no_tube_tp, difference,
):
    """驗收標準 2：兩組均接受端點分數，等於端點閾值的影像計入 TP。"""
    result = tube_recall(
        [0, 0.8, 1, 0, 1, 1], [1, 1, 1, 0, 0, 0],
        ['Z'] * 6, threshold=threshold, draws=5,
    )
    assert isinstance(result, dict)
    for name, tp in [('tube', tube_tp), ('no_tube', no_tube_tp)]:
        _assert_group(
            result[name], images=3, patients=1, tp=tp, fn=3 - tp,
            recall=tp / 3, interval=[tp / 3, tp / 3], valid=5,
        )
    _assert_count(result['unannotated'], 0)
    _assert_estimate(result['difference'], difference)
    _assert_interval(result['interval'], [difference, difference])
    _assert_count(result['valid'], 5)


def test_c3_non_palindromic_view_query_order():
    """驗收標準 3：非回文查詢依原序回傳各列，保留重複的 AP。"""
    result = view_baseline(
        ['PA', 'AP', 'PA'],
        [[1, 0], [0, 1], [0, 0]],
        ['PA', 'AP', 'AP'],
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result, [[0.5, 0], [0, 1], [0, 1]])


@pytest.mark.parametrize(
    ('views', 'expected'),
    [
        (
            ['AP', 'PA', 'PA', 'AP', 'AP', 'PA'],
            [
                [0, 1 / 2, 1],
                [2 / 3, 1 / 3, 1 / 3],
                [2 / 3, 1 / 3, 1 / 3],
                [0, 1 / 2, 1],
                [0, 1 / 2, 1],
                [2 / 3, 1 / 3, 1 / 3],
            ],
        ),
        (['PA', 'PA'], [[2 / 3, 1 / 3, 1 / 3]] * 2),
        (['AP', 'AP', 'AP'], [[0, 1 / 2, 1]] * 3),
    ],
)
def test_c3_unequal_train_counts_and_multicolumn_queries(views, expected):
    """驗收標準 3：不等量的 PA 與 AP 各自逐欄統計，查詢可重複或只選一種。"""
    result = view_baseline(
        ['PA', 'AP', 'PA', 'AP', 'PA'],
        [[1, 0, 0], [0, 1, 1], [1, 1, 0], [0, 0, 1], [0, 0, 1]],
        views,
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected), 3)
    np.testing.assert_allclose(result, expected)


def test_c4_same_direction_recalls_require_paired_differences():
    """驗收標準 4：兩組召回率同向且相等時，每輪差值皆為零。"""
    # 前四輪兩組皆為 1/2，末輪皆為 1，逐輪相減後五個差值皆為零。
    result = tube_recall(
        [0.8, 0.2, 0.9, 0.1], [1, 1, 0, 0],
        ['Z', 'A', 'Z', 'A'], threshold=0.5, draws=5,
    )
    assert isinstance(result, dict)
    for name in ('tube', 'no_tube'):
        _assert_group(
            result[name], images=2, patients=2, tp=1, fn=1,
            recall=0.5, interval=[0.5, 0.95], valid=5,
        )
    _assert_count(result['unannotated'], 0)
    _assert_estimate(result['difference'], 0)
    _assert_interval(result['interval'], [0, 0])
    _assert_count(result['valid'], 5)


@pytest.mark.parametrize(
    ('drains', 'higher_group', 'lower_group', 'difference', 'interval'),
    [
        (
            [None, 1, 0, 1, 0, 1, 0, 0, None],
            'tube', 'no_tube', 5 / 12, [5 / 12, 59 / 120],
        ),
        (
            [None, 0, 1, 0, 1, 0, 1, 1, None],
            'no_tube', 'tube', -5 / 12, [-59 / 120, -5 / 12],
        ),
    ],
)
def test_c4_swapped_groups_with_repeated_images_and_threshold_ties(
    drains, higher_group, lower_group, difference, interval,
):
    """驗收標準 4：跨組多張影像共同重抽，對調兩組後差值及區間反向。"""
    # 排除未標影像後首見順序為 Z、A。高召回組的 Z 為 2/2，A 為 0/1。
    # 低召回組的 Z 為 1/2，A 為 0/2。前四輪各抽一次，末輪重抽 Z 兩次。
    # 高、低兩組前四輪為 2/3、1/4，末輪為 1、1/2。
    # 配對差值前四輪為 5/12，末輪為 1/2，上界為 59/120。
    result = tube_recall(
        [1, 0.7, 0.7, 0.9, 0.6, 0.69, 0, 0.65, 1],
        drains,
        ['X', 'Z', 'Z', 'Z', 'Z', 'A', 'A', 'A', 'A'],
        threshold=0.7, draws=5,
    )
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 2)
    _assert_group(
        result[higher_group], images=3, patients=2, tp=2, fn=1,
        recall=2 / 3, interval=[2 / 3, 29 / 30], valid=5,
    )
    _assert_group(
        result[lower_group], images=4, patients=2, tp=1, fn=3,
        recall=1 / 4, interval=[1 / 4, 19 / 40], valid=5,
    )
    _assert_estimate(result['difference'], difference)
    _assert_interval(result['interval'], interval)
    _assert_count(result['valid'], 5)


@pytest.mark.parametrize(
    ('drains', 'tube_recall_value', 'no_tube_recall_value', 'difference'),
    [
        ([1, 0], 1, 0, 1),
        ([0, 1], 0, 1, -1),
    ],
    ids=['original-groups', 'swapped-groups'],
)
def test_c4_partial_overlap_counts_only_jointly_valid_draws(
    monkeypatch, drains, tube_recall_value, no_tube_recall_value, difference,
):
    """驗收標準 4：兩組各有效三輪，僅兩輪共同有效，對調分組後差值反號。"""
    monitor = _monitor_patient_samples(monkeypatch)
    monitor.return_value = iter([
        np.asarray([0, 0], dtype=np.intp),
        np.asarray([0, 1], dtype=np.intp),
        np.asarray([1, 1], dtype=np.intp),
        np.asarray([1, 0], dtype=np.intp),
    ])
    result = tube_recall(
        [0.9, 0.2], drains, ['P1', 'P2'], threshold=0.5, draws=4,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['P1', 'P2']
    _assert_count(kwargs['draws'], 4)
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=1, patients=1,
        tp=tube_recall_value, fn=1 - tube_recall_value,
        recall=tube_recall_value,
        interval=[tube_recall_value, tube_recall_value], valid=3,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1,
        tp=no_tube_recall_value, fn=1 - no_tube_recall_value,
        recall=no_tube_recall_value,
        interval=[no_tube_recall_value, no_tube_recall_value], valid=3,
    )
    _assert_estimate(result['difference'], difference)
    _assert_count(result['valid'], 2)
    _assert_interval(result['interval'], [difference, difference])


@pytest.mark.parametrize(
    ('drains', 'tube_expected', 'no_tube_expected', 'difference'),
    [
        (
            [1, 1, 0],
            (2, 2, 1, 1, 0.5, [0.5125, 0.9875], 2),
            (1, 1, 0, 1, 0, [0, 0], 1),
            0.5,
        ),
        (
            [0, 0, 1],
            (1, 1, 0, 1, 0, [0, 0], 1),
            (2, 2, 1, 1, 0.5, [0.5125, 0.9875], 2),
            -0.5,
        ),
    ],
    ids=['tube-only-second-draw', 'no-tube-only-second-draw'],
)
def test_c4_single_group_draw_contributes_to_its_own_interval(
    monkeypatch, drains, tube_expected, no_tube_expected, difference,
):
    """驗收標準 4：單組有效輪的極端召回率納入該組區間，差值只採共同有效輪。"""
    monitor = _monitor_patient_samples(monkeypatch)
    # 第一輪抽到 A、B，第二輪抽到 A、A。B 的兩張影像須一同納入。
    # A 所在組的召回率依序為 0.5、1，線性內插得 0.5125、0.9875。
    monitor.return_value = iter([
        np.asarray([0, 1, 2], dtype=np.intp),
        np.asarray([0, 0], dtype=np.intp),
    ])
    result = tube_recall(
        [0.9, 0.1, 0.2], drains, ['A', 'B', 'B'], threshold=0.5, draws=2,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['A', 'B', 'B']
    _assert_count(kwargs['draws'], 2)
    assert isinstance(result, dict)
    for name, expected in (
        ('tube', tube_expected), ('no_tube', no_tube_expected),
    ):
        images, patients, tp, fn, recall, interval, valid = expected
        _assert_group(
            result[name], images=images, patients=patients, tp=tp, fn=fn,
            recall=recall, interval=interval, valid=valid,
        )
    _assert_estimate(result['difference'], difference)
    _assert_count(result['valid'], 1)
    _assert_interval(result['interval'], [difference, difference])


def test_c4_four_patients_partial_draws_and_paired_percentiles(monkeypatch):
    """驗收標準 4：四名病人的部分有效輪分別納入組內區間，差值逐輪配對後內插。"""
    monitor = _monitor_patient_samples(monkeypatch)
    # A、B 為有管組，C、D 為無管組，各組前者命中、後者未命中。
    # 各輪的（有管召回率、無管召回率、差值）依序為
    # (1, None, None)、(None, 0, None)、(0.5, 0.5, 0)、
    # (2/3, 1, -1/3)、(0, 2/3, -2/3)。
    monitor.return_value = iter([
        np.asarray([0, 0, 0, 0], dtype=np.intp),
        np.asarray([3, 3, 3, 3], dtype=np.intp),
        np.asarray([0, 1, 2, 3], dtype=np.intp),
        np.asarray([0, 0, 1, 2], dtype=np.intp),
        np.asarray([1, 2, 2, 3], dtype=np.intp),
    ])
    result = tube_recall(
        [0.9, 0.1, 0.8, 0.2], [1, 1, 0, 0], ['A', 'B', 'C', 'D'],
        threshold=0.5, draws=5,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['A', 'B', 'C', 'D']
    _assert_count(kwargs['draws'], 5)
    assert isinstance(result, dict)
    # 兩組各自排序均為 [0, 0.5, 2/3, 1]，內插位置為 0.075、2.925。
    _assert_group(
        result['tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.0375, 0.975], valid=4,
    )
    _assert_group(
        result['no_tube'], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.0375, 0.975], valid=4,
    )
    # 共同有效差值排序為 [-2/3, -1/3, 0]，內插位置為 0.05、1.95。
    _assert_estimate(result['difference'], 0)
    _assert_count(result['valid'], 3)
    _assert_interval(result['interval'], [-0.65, -1 / 60])


@pytest.mark.parametrize(
    ('train_views', 'train_targets', 'views'),
    [
        (['PA', 'AP'], [[1, 0]], ['PA']),
        (['PA'], [[1, 0], [0, 1]], ['PA']),
        (
            ['PA', 'AP', 'PA', 'AP', 'PA'],
            [[1, 0], [0, 1], [0, 0], [1, 1]],
            ['PA', 'AP'],
        ),
        (
            ['AP', 'PA', 'AP', 'PA'],
            [[0, 1], [1, 0], [1, 1], [0, 0], [1, 0]],
            ['PA', 'AP'],
        ),
    ],
    ids=['extra-view', 'extra-target', 'interleaved-extra-view', 'interleaved-extra-target'],
)
def test_c3_reject_misaligned_training_rows(train_views, train_targets, views):
    """驗收標準 3：訓練拍攝方式與標籤列數不符時，兩個方向皆須拒絕。"""
    with pytest.raises(ValueError):
        view_baseline(train_views, train_targets, views)


@pytest.mark.parametrize(
    ('train_views', 'train_targets'),
    [
        ([], np.empty((0, 2))),
        (['PA', 'AP'], [[], []]),
        (['PA', 'AP'], [1, 0]),
        (['PA', 'AP'], [[[1, 0]], [[0, 1]]]),
        (['PA', 'AP'], [[1, -1], [0, 1]]),
        (['PA', 'AP'], [[1, 0], [2, 1]]),
        (['PA', 'AP'], [[1, 0], [0.5, 1]]),
        (['PA', 'AP'], [[1, 0], [0, float('nan')]]),
        (['PA', 'AP'], [[float('inf'), 0], [0, 1]]),
        (['PA', 'AP'], [[1, 0], [-float('inf'), 1]]),
    ],
    ids=[
        'zero-rows', 'zero-columns', 'one-dimensional', 'three-dimensional',
        'negative-label', 'above-one', 'fractional-label', 'nan',
        'positive-infinity', 'negative-infinity',
    ],
)
def test_c3_reject_invalid_training_target_matrix(train_views, train_targets):
    """驗收標準 3：訓練標籤須為含資料的二維有限二元矩陣。"""
    with pytest.raises(ValueError):
        view_baseline(train_views, train_targets, ['PA', 'AP'])


def _record_t06_patient_draws(monkeypatch):
    original = bootstrap.patient_samples
    monitor = _monitor_patient_samples(monkeypatch)
    consumed = []

    def record(*args, **kwargs):
        for indices in original(*args, **kwargs):
            consumed.append(indices.tolist())
            yield indices

    monitor.side_effect = record
    return monitor, consumed


def _assert_t06_patient_draws(monitor, consumed, expected_ids, expected_draws):
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == expected_ids
    _assert_count(kwargs['draws'], len(expected_draws))
    assert consumed == expected_draws


@pytest.mark.parametrize('include_unannotated', [False, True])
def test_c4_exact_seed42_shared_draw_sequence(monkeypatch, include_unannotated):
    """驗收標準 4：排除未標影像後，共同消耗種子 42 的完整五輪索引。"""
    scores = [0.8, 0.2, 0.1, 0.7]
    drains = [1, 1, 0, 0]
    patient_ids = ['Z', 'A', 'Z', 'A']
    if include_unannotated:
        scores = [0.99, 0.8, 0.2, 0.9, 0.1, 0.7, 0.01]
        drains = [None, 1, 1, None, 0, 0, None]
        patient_ids = ['X', 'Z', 'A', 'Z', 'Z', 'A', 'Y']
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall(scores, drains, patient_ids, threshold=0.5, draws=5)
    _assert_t06_patient_draws(
        monitor, consumed, ['Z', 'A', 'Z', 'A'],
        [
            [0, 2, 1, 3],
            [1, 3, 0, 2],
            [0, 2, 1, 3],
            [0, 2, 1, 3],
            [0, 2, 0, 2],
        ],
    )
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 3 if include_unannotated else 0)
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


@pytest.mark.parametrize(
    ('drain', 'present', 'absent'),
    [(1, 'tube', 'no_tube'), (0, 'no_tube', 'tube')],
)
def test_c4_real_draws_single_patient_in_either_group(
    monkeypatch, drain, present, absent,
):
    """驗收標準 4：單人僅有管或僅無管時，真實重抽只對非空組有效。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall(
        [0.9, 0.5, 0.2], [None, drain, drain], ['X', 'P', 'P'],
        threshold=0.5, draws=5,
    )
    _assert_t06_patient_draws(monitor, consumed, ['P', 'P'], [[0, 1]] * 5)
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 1)
    _assert_group(
        result[present], images=2, patients=1, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.5], valid=5,
    )
    _assert_group(
        result[absent], images=0, patients=0, tp=0, fn=0,
        recall=None, interval=[None, None], valid=0,
    )
    _assert_estimate(result['difference'], None)
    _assert_count(result['valid'], 0)
    _assert_interval(result['interval'], [None, None])


@pytest.mark.parametrize(
    ('scores', 'expected_tube', 'expected_no_tube', 'difference'),
    [
        ([0.8, 0.2], 1, 0, 1),
        ([0.2, 0.8], 0, 1, -1),
    ],
)
def test_c4_real_draws_one_patient_shared_by_both_groups(
    monkeypatch, scores, expected_tube, expected_no_tube, difference,
):
    """驗收標準 4：同一病人同時有兩種胸管標記時，每輪均保留兩張影像。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall(scores, [1, 0], ['P', 'P'], threshold=0.5, draws=5)
    _assert_t06_patient_draws(monitor, consumed, ['P', 'P'], [[0, 1]] * 5)
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 0)
    for name, recall in [('tube', expected_tube), ('no_tube', expected_no_tube)]:
        _assert_group(
            result[name], images=1, patients=1, tp=recall, fn=1 - recall,
            recall=recall, interval=[recall, recall], valid=5,
        )
    _assert_estimate(result['difference'], difference)
    _assert_count(result['valid'], 5)
    _assert_interval(result['interval'], [difference, difference])


@pytest.mark.parametrize(
    ('drains', 'first_group', 'second_group', 'difference'),
    [
        ([1, 0], 'tube', 'no_tube', 1),
        ([0, 1], 'no_tube', 'tube', -1),
    ],
)
def test_c4_real_draws_disjoint_single_patient_groups(
    monkeypatch, drains, first_group, second_group, difference,
):
    """驗收標準 4：兩組各一名不同病人時，末輪只計入首位病人所在組。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall(
        [0.8, 0.2], drains, ['Z', 'A'], threshold=0.5, draws=5,
    )
    _assert_t06_patient_draws(
        monitor, consumed, ['Z', 'A'],
        [[0, 1], [1, 0], [0, 1], [0, 1], [0, 0]],
    )
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 0)
    _assert_group(
        result[first_group], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=5,
    )
    _assert_group(
        result[second_group], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=4,
    )
    _assert_estimate(result['difference'], difference)
    _assert_count(result['valid'], 4)
    _assert_interval(result['interval'], [difference, difference])


@pytest.mark.parametrize(
    ('drains', 'first_group', 'second_group', 'difference_interval'),
    [
        ([1, 1, 0, 0], 'tube', 'no_tube', [0, 0.4625]),
        ([0, 0, 1, 1], 'no_tube', 'tube', [-0.4625, 0]),
    ],
)
@pytest.mark.parametrize('monitored', [False, True])
def test_c4_real_draws_disjoint_multiple_patients(
    monkeypatch, drains, first_group, second_group, difference_interval, monitored,
):
    """驗收標準 4：不重疊多病人以真實抽樣計算有效輪數，監控前後結果一致。"""
    if monitored:
        monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall(
        [0.99, 0.9, 0.1, 0.01, 0.8, 0.2],
        [None, drains[0], drains[1], None, drains[2], drains[3]],
        ['X', 'A', 'B', 'A', 'C', 'D'],
        threshold=0.5, draws=5,
    )
    if monitored:
        _assert_t06_patient_draws(
            monitor, consumed, ['A', 'B', 'C', 'D'],
            [
                [0, 3, 2, 1],
                [1, 3, 0, 2],
                [0, 0, 2, 3],
                [2, 3, 2, 3],
                [2, 0, 3, 1],
            ],
        )
    # 首組有效召回率為 0.5、0.5、1、0.5，次組五輪皆為 0.5。
    # 第四輪只有次組有效，配對差值只使用其餘四輪。
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 2)
    _assert_group(
        result[first_group], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.9625], valid=4,
    )
    _assert_group(
        result[second_group], images=2, patients=2, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.5], valid=5,
    )
    _assert_estimate(result['difference'], 0)
    _assert_count(result['valid'], 4)
    _assert_interval(result['interval'], difference_interval)


def test_c4_default_draws_real_disjoint_two_patients(monkeypatch):
    """驗收標準 4：省略 draws 時共同重抽 2000 輪，依各組與配對有效輪數計算區間。"""
    from collections import Counter

    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall([0.8, 0.2], [1, 0], ['Z', 'A'], threshold=0.5)

    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['Z', 'A']
    _assert_count(kwargs.get('draws', 2000), 2000)
    assert len(consumed) == 2000
    # 種子 42 的獨立已知抽樣摘要，保留每輪索引的先後順序。
    assert Counter(tuple(indices) for indices in consumed) == {
        (0, 0): 504,
        (1, 1): 498,
        (0, 1): 494,
        (1, 0): 504,
    }

    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 0)
    _assert_group(
        result['tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=1502,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=1496,
    )
    _assert_estimate(result['difference'], 1)
    _assert_count(result['valid'], 998)
    _assert_interval(result['interval'], [1, 1])
    assert isinstance(result['auroc_reason'], str)
    assert '無陰性' in result['auroc_reason']


@pytest.mark.parametrize('threshold', [0, 0.5, 1])
@pytest.mark.parametrize('options', [{}, {'draws': 1}, {'draws': 5}])
def test_c5_empty_inputs_return_empty_groups_without_sampling(
    monkeypatch, threshold, options,
):
    """驗收標準 5：三個輸入全空且閾值合法時回報完整空群統計，不重抽病人。"""
    monitor = _monitor_patient_samples(monkeypatch)
    result = tube_recall([], [], [], threshold=threshold, **options)
    monitor.assert_not_called()
    assert isinstance(result, dict)
    for name in ('tube', 'no_tube'):
        _assert_group(
            result[name], images=0, patients=0, tp=0, fn=0,
            recall=None, interval=[None, None], valid=0,
        )
    _assert_count(result['unannotated'], 0)
    _assert_count(result['valid'], 0)
    assert result['difference'] is None
    _assert_interval(result['interval'], [None, None])
    assert isinstance(result['auroc_reason'], str)
    assert '無陰性' in result['auroc_reason']


@pytest.mark.parametrize(
    'threshold', [-0.01, 1.01, float('nan'), float('inf'), -float('inf')],
)
def test_c5_empty_inputs_reject_invalid_threshold(monkeypatch, threshold):
    """驗收標準 5：三個輸入全空時仍須拒絕越界或非有限閾值，且不重抽。"""
    monitor = _monitor_patient_samples(monkeypatch)
    with pytest.raises(ValueError):
        tube_recall([], [], [], threshold=threshold, draws=5)
    monitor.assert_not_called()


@pytest.mark.parametrize('draws', [0, -1, 1.5, 1.0, True, False, '5', None])
def test_c5_empty_inputs_reject_invalid_draws(monkeypatch, draws):
    """驗收標準 5：三個輸入全空時仍須依 T05 驗證正整數重抽次數，且不重抽。"""
    monitor = _monitor_patient_samples(monkeypatch)
    with pytest.raises(ValueError):
        tube_recall([], [], [], threshold=0.5, draws=draws)
    monitor.assert_not_called()


def test_c5_default_draws_both_groups_always_valid(monkeypatch):
    """驗收標準 5：省略 draws 時共同重抽 2000 次，兩組及差值皆有 2000 輪有效。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall(
        [0.8, 0.2, 0.5], [1, 1, 0], ['P', 'P', 'P'], threshold=0.5,
    )
    monitor.assert_called_once()
    args, kwargs = monitor.call_args
    sampled_ids = args[0] if args else kwargs['patient_ids']
    assert list(sampled_ids) == ['P', 'P', 'P']
    _assert_count(kwargs.get('draws', 2000), 2000)
    assert consumed == [[0, 1, 2]] * 2000
    assert isinstance(result, dict)
    _assert_group(
        result['tube'], images=2, patients=1, tp=1, fn=1,
        recall=0.5, interval=[0.5, 0.5], valid=2000,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=2000,
    )
    _assert_count(result['unannotated'], 0)
    _assert_count(result['valid'], 2000)
    _assert_estimate(result['difference'], -0.5)
    _assert_interval(result['interval'], [-0.5, -0.5])


@pytest.mark.parametrize('columns', [1, 2, 14])
@pytest.mark.parametrize('train_views', [['PA'], ['AP'], ['PA', 'AP', 'PA']])
def test_c5_empty_view_query_preserves_training_columns(columns, train_views):
    """驗收標準 5：合法訓練資料搭配空查詢時，保留 1、2 或 14 欄的二維陣列形狀。"""
    train_targets = [
        [(row + column) % 2 for column in range(columns)]
        for row in range(len(train_views))
    ]
    result = view_baseline(train_views, train_targets, [])
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape == (0, columns)
    assert result.size == 0
    np.testing.assert_array_equal(result, np.empty((0, columns)))


@pytest.mark.parametrize(
    ('train_views', 'train_targets'),
    [
        ([], []),
        ([], np.empty((0, 1))),
        ([], np.empty((0, 2))),
        ([], np.empty((0, 14))),
        ([], np.empty((0, 0))),
        (['PA'], [[]]),
        (['PA', 'AP'], np.empty((2, 0))),
    ],
    ids=[
        'empty-lists', 'zero-rows-one-column', 'zero-rows-two-columns',
        'zero-rows-fourteen-columns', 'zero-rows-zero-columns',
        'one-row-zero-columns', 'two-rows-zero-columns',
    ],
)
def test_c5_empty_view_query_rejects_empty_training_matrix(
    train_views, train_targets,
):
    """驗收標準 5：空查詢仍禁止空訓練集、零列或零欄訓練矩陣。"""
    with pytest.raises(ValueError):
        view_baseline(train_views, train_targets, [])


@pytest.mark.parametrize(
    ('train_views', 'train_targets'),
    [
        (['PA', 'AP'], [[1, 0]]),
        (['PA'], [[1, 0], [0, 1]]),
        ([], [[1, 0]]),
        (['AP'], np.empty((0, 2))),
    ],
    ids=['extra-view', 'extra-target', 'no-training-views', 'no-training-targets'],
)
def test_c5_empty_view_query_rejects_misaligned_training_rows(
    train_views, train_targets,
):
    """驗收標準 5：空查詢仍須驗證訓練拍攝方式與標籤列數雙向對齊。"""
    with pytest.raises(ValueError):
        view_baseline(train_views, train_targets, [])


@pytest.mark.parametrize(
    'train_views',
    [['LAT', 'AP'], ['PA', 'LAT'], ['PA', 'pa'], ['AP', 'UNKNOWN']],
)
def test_c5_empty_view_query_rejects_invalid_training_views(train_views):
    """驗收標準 5：空查詢仍須逐列拒絕 PA、AP 以外的訓練拍攝方式。"""
    with pytest.raises(ValueError):
        view_baseline(train_views, [[1, 0], [0, 1]], [])


@pytest.mark.parametrize(
    'train_targets',
    [
        [1, 0],
        [[[1, 0]], [[0, 1]]],
        [[1, -1], [0, 1]],
        [[1, 0], [2, 1]],
        [[1, 0], [0, 0.5]],
        [[1, 0], [0, float('nan')]],
        [[float('inf'), 0], [0, 1]],
        [[1, 0], [-float('inf'), 1]],
    ],
    ids=[
        'one-dimensional', 'three-dimensional', 'negative-label',
        'above-one', 'fractional-label', 'nan', 'positive-infinity',
        'negative-infinity',
    ],
)
def test_c5_empty_view_query_rejects_invalid_training_targets(train_targets):
    """驗收標準 5：空查詢仍須先驗證訓練標籤為二維有限的 0/1 矩陣。"""
    with pytest.raises(ValueError):
        view_baseline(['PA', 'AP'], train_targets, [])


@pytest.mark.parametrize('trained', ['AP', 'PA'])
def test_c3_single_training_row_supports_same_view(trained):
    """驗收標準 3：單筆訓練、單筆查詢也須保留兩欄標籤。"""
    actual = view_baseline([trained], [[1, 0]], [trained])
    assert isinstance(actual, np.ndarray)
    assert actual.shape == (1, 2)
    np.testing.assert_array_equal(actual, [[1, 0]])


@pytest.mark.parametrize(('trained', 'absent'), [('AP', 'PA'), ('PA', 'AP')])
@pytest.mark.parametrize('query', ['absent', 'first', 'last'])
def test_c3_multiple_training_rows_do_not_supply_absent_view(trained, absent, query):
    """驗收標準 3：相同的兩筆合法訓練資料只可查詢實際出現的拍攝方式。"""
    train_views = [trained, trained]
    labels = [[1, 0], [0, 1]]
    views = {'absent': [absent], 'first': [absent, trained], 'last': [trained, absent]}
    with pytest.raises(ValueError) as error:
        view_baseline(train_views, labels, views[query])
    assert 'empty train_targets' not in str(error.value)
    actual = view_baseline(train_views, labels, [trained])
    assert isinstance(actual, np.ndarray)
    assert actual.shape == (1, 2)
    np.testing.assert_array_equal(actual, [[0.5, 0.5]])


@pytest.mark.parametrize('views', [[], ['PA'], ['AP'], ['PA', 'AP']])
def test_c3_zero_rows_rejected_before_query_lookup(views):
    """驗收標準 3：查詢有無資料均先辨識相同的零列訓練矩陣錯誤。"""
    with pytest.raises(ValueError, match='empty train_targets'):
        view_baseline([], np.empty((0, 2)), views)


def test_c4_one_real_draw_with_disjoint_patients(monkeypatch):
    """驗收標準 4：兩人以種子 42 共同重抽一次，兩組與差值都只有一個有效值。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall([0.9, 0.2], [1, 0], ['P1', 'P2'], threshold=0.5, draws=1)
    _assert_t06_patient_draws(monitor, consumed, ['P1', 'P2'], [[0, 1]])
    assert isinstance(result, dict)
    _assert_count(result['unannotated'], 0)
    _assert_group(
        result['tube'], images=1, patients=1, tp=1, fn=0,
        recall=1, interval=[1, 1], valid=1,
    )
    _assert_group(
        result['no_tube'], images=1, patients=1, tp=0, fn=1,
        recall=0, interval=[0, 0], valid=1,
    )
    _assert_estimate(result['difference'], 1)
    _assert_count(result['valid'], 1)
    _assert_interval(result['interval'], [1, 1])


@pytest.mark.parametrize(
    ('drain', 'present', 'absent'),
    [(1, 'tube', 'no_tube'), (0, 'no_tube', 'tube')],
)
@pytest.mark.parametrize(
    'ids',
    [
        pytest.param(['A', 'a', ' A', 'A ', 'A'], id='case-and-spaces'),
        pytest.param(['A', 'a', '01', '1', 'A'], id='leading-zero'),
        pytest.param(['01', '1', '02', '2', '01'], id='numeric-strings'),
    ],
)
def test_c1_patient_ids_remain_distinct_by_exact_string(monkeypatch, drain, present, absent, ids):
    """驗收標準 1：病人數和重抽皆按字串原值，保留大小寫、兩端空白及前導零。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    result = tube_recall([0.9] * 5, [drain] * 5, ids.copy(), threshold=0.5, draws=2)
    _assert_t06_patient_draws(monitor, consumed, ids, [[0, 4, 3, 2, 1], [1, 3, 0, 4, 2]])
    _assert_group(
        result[present], images=5, patients=4, tp=5, fn=0,
        recall=1, interval=[1, 1], valid=2,
    )
    _assert_group(
        result[absent], images=0, patients=0, tp=0, fn=0,
        recall=None, interval=[None, None], valid=0,
    )
    _assert_count(result['unannotated'], 0)
    _assert_count(result['valid'], 0)
    _assert_estimate(result['difference'], None)
    _assert_interval(result['interval'], [None, None])
    assert '無陰性' in result['auroc_reason']


def test_c1_shared_exact_ids_counted_separately_per_group(monkeypatch):
    """驗收標準 1：兩組病人皆保留原字串，跨組重抽同一病人時保留兩張影像。"""
    monitor, consumed = _record_t06_patient_draws(monkeypatch)
    ids = ['A', 'a', ' A', 'A '] * 2
    result = tube_recall(
        [0.9] * 4 + [0.1] * 4, [1] * 4 + [0] * 4, ids.copy(), threshold=0.5, draws=2,
    )
    _assert_t06_patient_draws(
        monitor, consumed, ids, [[0, 4, 3, 7, 2, 6, 1, 5], [1, 5, 3, 7, 0, 4, 2, 6]],
    )
    _assert_group(
        result['tube'], images=4, patients=4, tp=4, fn=0,
        recall=1, interval=[1, 1], valid=2,
    )
    _assert_group(
        result['no_tube'], images=4, patients=4, tp=0, fn=4,
        recall=0, interval=[0, 0], valid=2,
    )
    _assert_count(result['unannotated'], 0)
    _assert_count(result['valid'], 2)
    _assert_estimate(result['difference'], 1)
    _assert_interval(result['interval'], [1, 1])
    assert '無陰性' in result['auroc_reason']


@pytest.mark.parametrize('score', [1.01, -0.01, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('index', [0, 1])
def test_c2_all_unannotated_invalid_probability_never_sampled(monkeypatch, score, index):
    """驗收標準 2：全未標註仍先檢查每列機率，非法時不進行重抽。"""
    monitor = _monitor_patient_samples(monkeypatch)
    scores = [0.8, 0.8]
    scores[index] = score
    with pytest.raises(ValueError):
        tube_recall(scores, [None, None], ['Z', 'A'], threshold=0.7, draws=1)
    monitor.assert_not_called()
