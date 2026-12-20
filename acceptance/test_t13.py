import json

import numpy as np
import pytest

from chestxraylab.bootstrap import intervals
from chestxraylab.group_metrics import group_metrics


@pytest.fixture
def cohort():
    targets = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [0, 1], [0, 1]])
    scores = np.array(
        [[0.6, 0.3], [0.6, 0.2], [0.4, 0.3], [0.2, 0.1], [0.7, 0.8], [0.1, 0.9]]
    )
    patients = ['z', 'a', 'z', 'b', 'c', 'a']
    thresholds = np.array([0.6, 0.3])
    reference = np.array(
        [[0.9, 0.9], [0.1, 0.1], [0.8, 0.2], [0.2, 0.8], [0.3, 0.3], [0.4, 0.4]]
    )
    return targets, scores, patients, thresholds, reference


def _assert_value(actual, expected):
    if expected is None:
        assert actual is None
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_value(actual[key], value)
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        assert len(actual) == len(expected)
        for item, value in zip(actual, expected, strict=True):
            _assert_value(item, value)
    elif isinstance(expected, int):
        assert type(actual) is int
        assert actual == expected
    else:
        assert isinstance(actual, float)
        assert actual == pytest.approx(expected, abs=1e-10, rel=0)


def _assert_report(report, images, patients, columns):
    assert isinstance(report, dict)
    json.dumps(report, allow_nan=False)
    _assert_value(report['images'], images)
    _assert_value(report['patients'], patients)
    assert isinstance(report['columns'], list)
    assert len(report['columns']) == len(columns)
    for actual, expected in zip(report['columns'], columns, strict=True):
        assert isinstance(actual, dict)
        for key, value in expected.items():
            _assert_value(actual[key], value)


def _mixed_columns():
    return [
        {
            'positives': 2, 'prevalence': 2 / 6, 'threshold': 0.6,
            'tp': 1, 'fn': 1, 'tn': 2, 'fp': 2,
            'sensitivity': 0.5, 'specificity': 0.5,
        },
        {
            'positives': 4, 'prevalence': 4 / 6, 'threshold': 0.3,
            'tp': 3, 'fn': 1, 'tn': 1, 'fp': 1,
            'sensitivity': 0.75, 'specificity': 0.5,
        },
    ]


@pytest.mark.parametrize('paired', [False, True])
def test_c1_fixed_thresholds_and_image_counts(cohort, paired):
    """驗收標準 1：依原欄序及固定閾值統計影像，配對時仍只計算 scores。"""
    targets, scores, patients, thresholds, reference = cohort
    options = {'reference': reference} if paired else {}
    report = group_metrics(targets, scores, patients, thresholds, draws=17, **options)
    _assert_report(report, 6, 4, _mixed_columns())


def test_c1_threshold_endpoints_and_zero_rates():
    """驗收標準 1：閾值端點也採大於等於，分母非零時保留零比率。"""
    targets = np.array([[1, 0], [0, 1], [0, 1]])
    scores = np.array([[0.0, 1.0], [0.2, 0.9], [1.0, 0.0]])
    report = group_metrics(targets, scores, ['b', 'a', 'b'], np.array([0.0, 1.0]), draws=7)
    _assert_report(report, 3, 2, [
        {
            'positives': 1, 'prevalence': 1 / 3, 'threshold': 0.0,
            'tp': 1, 'fn': 0, 'tn': 0, 'fp': 2,
            'sensitivity': 1.0, 'specificity': 0.0,
        },
        {
            'positives': 2, 'prevalence': 2 / 3, 'threshold': 1.0,
            'tp': 0, 'fn': 2, 'tn': 0, 'fp': 1,
            'sensitivity': 0.0, 'specificity': 0.0,
        },
    ])


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('draws', [1, 37, 113])
def test_c2_patient_bootstrap_and_paired_differences(cohort, paired, draws):
    """驗收標準 2：多圖病人與同分資料沿用 T05 的逐輪單版或配對區間。"""
    targets, scores, patients, thresholds, reference = cohort
    other = reference if paired else None
    expected = intervals(targets, scores, patients, reference=other, draws=draws)
    report = group_metrics(
        targets, scores, patients, thresholds, reference=other, draws=draws
    )
    assert isinstance(report, dict)
    json.dumps(report, allow_nan=False)
    ranking = report['ranking']
    _assert_value(ranking, expected)
    # 第一欄兩個陽性分別贏過 2.5 與 2 個陰性，參考版完全排序正確。
    _assert_value(ranking['auroc'][0]['estimate'], 4.5 / 8 - (1.0 if paired else 0.0))
    # 第二欄參考版的陰性分數均高於陽性，故配對差為正。
    _assert_value(ranking['auroc'][1]['estimate'], 6.5 / 8)


def test_c2_default_draws():
    """驗收標準 2：省略 draws 時使用預設的 2000 輪病人重抽。"""
    targets = np.array([[1], [0]])
    scores = np.array([[0.8], [0.2]])
    report = group_metrics(targets, scores, ['x', 'x'], np.array([0.7]))
    assert isinstance(report, dict)
    record = {'estimate': 1.0, 'low': 1.0, 'high': 1.0, 'valid': 2000, 'draws': 2000}
    _assert_value(report['ranking'], {
        'auroc': [record], 'auprc': [record],
        'macro_auroc': record, 'macro_auprc': record,
    })


def _invalid(draws):
    return {'estimate': None, 'low': None, 'high': None, 'valid': 0, 'draws': draws}


def _constant_columns():
    return [
        {
            'positives': 0, 'prevalence': 0.0, 'threshold': 0.6,
            'tp': 0, 'fn': 0, 'tn': 3, 'fp': 3,
            'sensitivity': None, 'specificity': 0.5,
        },
        {
            'positives': 6, 'prevalence': 1.0, 'threshold': 0.3,
            'tp': 4, 'fn': 2, 'tn': 0, 'fp': 0,
            'sensitivity': 4 / 6, 'specificity': None,
        },
    ]


@pytest.mark.parametrize('paired', [False, True])
def test_c3_partial_single_label_columns(cohort, paired):
    """驗收標準 3：部分欄失效時保留原欄序、有效欄的 T05 結果與無效輪數。"""
    targets, scores, patients, thresholds, reference = cohort
    draws = 73
    other = reference if paired else None
    valid = intervals(targets, scores, patients, reference=other, draws=draws)
    labels = np.column_stack((np.zeros(6, dtype=int), targets[:, 0], np.ones(6, dtype=int), targets[:, 1]))
    probabilities = scores[:, [0, 0, 1, 1]]
    comparison = reference[:, [0, 0, 1, 1]] if paired else None
    report = group_metrics(
        labels, probabilities, patients, thresholds[[0, 0, 1, 1]],
        reference=comparison, draws=draws,
    )
    constant = _constant_columns()
    mixed = _mixed_columns()
    _assert_report(report, 6, 4, [constant[0], mixed[0], constant[1], mixed[1]])
    missing = _invalid(draws)
    expected = {}
    for metric in ('auroc', 'auprc'):
        expected[metric] = [missing, valid[metric][0], missing, valid[metric][1]]
        expected[f'macro_{metric}'] = missing
    _assert_value(report['ranking'], expected)
    assert 0 < report['ranking']['auroc'][1]['valid'] < draws


@pytest.mark.parametrize('paired', [False, True])
def test_c3_all_single_label_columns(cohort, paired):
    """驗收標準 3：全欄失效時仍統計固定閾值，兩項逐欄及完整 macro 均無法估計。"""
    _, scores, patients, thresholds, reference = cohort
    targets = np.array([[0, 1]] * 6)
    draws = 19
    report = group_metrics(
        targets, scores, patients, thresholds,
        reference=reference if paired else None, draws=draws,
    )
    _assert_report(report, 6, 4, _constant_columns())
    missing = _invalid(draws)
    _assert_value(report['ranking'], {
        'auroc': [missing, missing], 'auprc': [missing, missing],
        'macro_auroc': missing, 'macro_auprc': missing,
    })
