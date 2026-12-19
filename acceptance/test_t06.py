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
