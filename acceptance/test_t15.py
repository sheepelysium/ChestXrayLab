from numbers import Integral, Real

import pytest

from chestxraylab.audit import tube_recall
from chestxraylab.strata import stratify


def _assert_tube(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_tube(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for item, value in zip(actual, expected, strict=True):
            _assert_tube(item, value)
    else:
        assert actual == expected


def _assert_groups(result):
    assert isinstance(result, dict)
    assert set(result) == {'PA', 'AP'}
    for group in result.values():
        assert isinstance(group, dict)
        assert set(group) == {'tube', 'median', 'paired_n', 'paired_mean'}


def _assert_number(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert isinstance(actual, Real) and not isinstance(actual, bool)
        assert actual == pytest.approx(expected, abs=1e-6, rel=0)


def _assert_median(group, expected):
    actual = group['median']
    assert isinstance(actual, list)
    assert len(actual) == 2
    for value, target in zip(actual, expected, strict=True):
        _assert_number(value, target)


def _assert_pair(group, count, mean):
    assert isinstance(group['paired_n'], Integral)
    assert not isinstance(group['paired_n'], bool)
    assert group['paired_n'] == count
    _assert_number(group['paired_mean'], mean)


def test_c1_interleaved_views_preserve_t06_order_and_threshold():
    """驗收標準 1：交錯拍攝群保留原序、固定閾值、未標數及完整 T06 統計。"""
    result = stratify(
        [0.8, 0.6, 0.2, 0.9, 0.99, 0.3, 0.1, 0.4, 0.7, 0.8, 0.01],
        [1, 1, 1, 0, None, 1, 0, 1, 0, None, None],
        ['Z', 'b', 'A', 'a', 'U', 'c', 'Z', 'b', 'A', 'd', 'A'],
        ['PA', 'AP', 'PA', 'AP', 'PA', 'AP', 'PA', 'AP', 'PA', 'AP', 'PA'],
        threshold=0.7,
        draws=5,
    )
    _assert_groups(result)
    expected_pa = tube_recall(
        [0.8, 0.2, 0.99, 0.1, 0.7, 0.01],
        [1, 1, None, 0, 0, None],
        ['Z', 'A', 'U', 'Z', 'A', 'A'],
        threshold=0.7,
        draws=5,
    )
    expected_ap = tube_recall(
        [0.6, 0.9, 0.3, 0.4, 0.8],
        [1, 0, 1, 1, None],
        ['b', 'a', 'c', 'b', 'd'],
        threshold=0.7,
        draws=5,
    )
    _assert_tube(result['PA']['tube'], expected_pa)
    _assert_tube(result['AP']['tube'], expected_ap)
    _assert_median(result['PA'], [0.5, 0.4])
    _assert_median(result['AP'], [0.4, 0.9])
    pa = result['PA']['tube']
    assert pa['unannotated'] == 2
    assert pa['tube']['tp'] == pa['no_tube']['tp'] == 1
    assert pa['valid'] == 5
    assert pa['interval'] == pytest.approx([0.0, 0.9], abs=1e-6, rel=0)
    assert result['AP']['tube']['unannotated'] == 1
    assert result['AP']['tube']['tube']['tp'] == 0


def test_c1_default_draws_and_image_level_medians():
    """驗收標準 1：預設重抽 2000 次，中位數按影像計算並依有管、無管排列。"""
    result = stratify(
        [0.1, 0.8, 0.3, 0.2, 0.9, 0.6, 0.5, 0.4],
        [1, 0, 1, 1, 1, 0, 0, 0],
        ['x', 'x', 'x', 'y', 'z', 'y', 'z', 'x'],
        ['PA', 'PA', 'PA', 'AP', 'PA', 'AP', 'PA', 'PA'],
        threshold=0.6,
    )
    _assert_groups(result)
    _assert_tube(
        result['PA']['tube'],
        tube_recall(
            [0.1, 0.8, 0.3, 0.9, 0.5, 0.4],
            [1, 0, 1, 1, 0, 0],
            ['x', 'x', 'x', 'z', 'z', 'x'],
            threshold=0.6,
            draws=2000,
        ),
    )
    _assert_tube(
        result['AP']['tube'],
        tube_recall([0.2, 0.6], [1, 0], ['y', 'y'], threshold=0.6, draws=2000),
    )
    _assert_median(result['PA'], [0.3, 0.5])
    _assert_median(result['AP'], [0.2, 0.6])
    assert result['AP']['tube']['valid'] == 2000


def test_c1_single_status_and_unannotated_groups():
    """驗收標準 1：缺少胸管狀態時對應中位數為 None，未標影像仍列入未標數。"""
    result = stratify(
        [0.2, 0.9, 0.8, 0.1, 0.6, 0.7],
        [1, 0, None, None, 1, 0],
        ['a', 'b', 'a', 'b', 'c', 'd'],
        ['PA', 'AP', 'PA', 'AP', 'PA', 'AP'],
        threshold=0.6,
        draws=7,
    )
    _assert_groups(result)
    _assert_median(result['PA'], [0.4, None])
    _assert_median(result['AP'], [None, 0.8])
    _assert_tube(
        result['PA']['tube'],
        tube_recall([0.2, 0.8, 0.6], [1, None, 1], ['a', 'a', 'c'], threshold=0.6, draws=7),
    )
    _assert_tube(
        result['AP']['tube'],
        tube_recall([0.9, 0.1, 0.7], [0, None, 0], ['b', 'b', 'd'], threshold=0.6, draws=7),
    )


def test_c2_patient_equal_weight_with_unequal_images_and_ties():
    """驗收標準 2：同群內先算每人兩種狀態均值之差，再按病人等權平均，保留同分者。"""
    result = stratify(
        [0.9, 0.1, 0.7, 0.3, 0.8, 0.2, 0.4, 0.6, 0.5, 0.5, 1.0, 0.0, 0.99],
        [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, None, 1, 0],
        ['a', 'a', 'a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'b', 'd', 'e'],
        ['PA'] * 13,
        threshold=0.65,
        draws=9,
    )
    _assert_groups(result)
    # a 為 0.8 - 0.2，b 為 0.2 - 0.5，c 同分仍計入分母。
    _assert_pair(result['PA'], 3, 0.1)


def test_c2_same_patient_is_paired_independently_in_each_view():
    """驗收標準 2：同一病人可在兩群獨立配對，跨群才湊齊的狀態不得納入。"""
    result = stratify(
        [0.9, 0.1, 0.3, 0.8, 0.7, 0.2, 0.4, 0.6, 0.99, 0.01],
        [1, 1, 0, 0, 1, 0, 1, 0, None, None],
        ['both', 'both', 'both', 'both', 'cross', 'cross', 'ap', 'ap', 'both', 'cross'],
        ['PA', 'AP', 'PA', 'AP', 'PA', 'AP', 'AP', 'AP', 'PA', 'PA'],
        threshold=0.55,
        draws=11,
    )
    _assert_groups(result)
    _assert_pair(result['PA'], 1, 0.6)
    _assert_pair(result['AP'], 2, -0.45)


def test_c2_no_pairs_despite_both_statuses_and_cross_view_matches():
    """驗收標準 2：兩群皆有兩種狀態但無群內配對時回傳 0 和 None。"""
    result = stratify(
        [0.9, 0.2, 0.8, 0.1, 0.7, 0.3, 0.4, 0.6, 0.5, 0.5],
        [1, 0, 1, 0, None, None, 1, 0, 1, 0],
        ['a', 'a', 'b', 'b', 'a', 'b', '01', '1', 'A', 'a '],
        ['PA', 'AP', 'AP', 'PA', 'PA', 'AP', 'PA', 'PA', 'PA', 'PA'],
        threshold=0.5,
        draws=7,
    )
    _assert_groups(result)
    _assert_pair(result['PA'], 0, None)
    _assert_pair(result['AP'], 0, None)


def test_c2_tied_scores_produce_zero_not_missing():
    """驗收標準 2：同人有管與無管分數相同仍算配對，平均差為零。"""
    result = stratify(
        [0.42, 0.42, 0.42, 0.99],
        [1, 0, 0, None],
        ['p', 'p', 'p', 'p'],
        ['AP'] * 4,
        threshold=0.42,
        draws=3,
    )
    _assert_groups(result)
    _assert_pair(result['AP'], 1, 0.0)


@pytest.mark.parametrize(('present', 'missing'), [('PA', 'AP'), ('AP', 'PA')])
def test_c3_missing_view_uses_empty_t06_semantics(present, missing):
    """驗收標準 3：缺任一拍攝群仍回傳兩鍵，空群沿用 T06 空輸入語義。"""
    result = stratify(
        [0.8, 0.2, 0.9],
        [1, 0, None],
        ['p', 'p', 'q'],
        [present] * 3,
        threshold=0.75,
        draws=13,
    )
    _assert_groups(result)
    _assert_tube(result[missing]['tube'], tube_recall([], [], [], threshold=0.75, draws=13))
    _assert_median(result[missing], [None, None])
    _assert_pair(result[missing], 0, None)
    _assert_tube(
        result[present]['tube'],
        tube_recall([0.8, 0.2, 0.9], [1, 0, None], ['p', 'p', 'q'], threshold=0.75, draws=13),
    )
    _assert_median(result[present], [0.8, 0.2])
    _assert_pair(result[present], 1, 0.6)


def test_c3_empty_inputs():
    """驗收標準 3：所有輸入皆空時兩個拍攝群均回傳完整空群結果。"""
    result = stratify([], [], [], [], threshold=0.4, draws=3)
    _assert_groups(result)
    for view in ('PA', 'AP'):
        _assert_tube(result[view]['tube'], tube_recall([], [], [], threshold=0.4, draws=3))
        _assert_median(result[view], [None, None])
        _assert_pair(result[view], 0, None)


def test_c3_unannotated_is_distinct_from_missing_view():
    """驗收標準 3：全未標群保留未標數，與真正缺席的空群區分。"""
    result = stratify(
        [0.0, 1.0], [None, None], ['p', 'q'], ['AP', 'AP'], threshold=1.0, draws=4
    )
    _assert_groups(result)
    _assert_tube(
        result['AP']['tube'],
        tube_recall([0.0, 1.0], [None, None], ['p', 'q'], threshold=1.0, draws=4),
    )
    _assert_tube(result['PA']['tube'], tube_recall([], [], [], threshold=1.0, draws=4))
    for view in ('PA', 'AP'):
        _assert_median(result[view], [None, None])
        _assert_pair(result[view], 0, None)


@pytest.mark.parametrize('bad_view', ['LAT', 'pa', 'ap', ' PA', 'AP ', '', None, 1])
def test_c3_rejects_invalid_views_even_on_unannotated_rows(bad_view):
    """驗收標準 3：只接受 PA、AP，未標影像的錯誤拍攝值也須拒絕。"""
    with pytest.raises(ValueError):
        stratify([0.8, 0.2], [1, None], ['a', 'b'], ['PA', bad_view], threshold=0.5, draws=3)


@pytest.mark.parametrize('column', [0, 1, 2, 3], ids=['scores', 'drains', 'patients', 'views'])
@pytest.mark.parametrize('change', ['short', 'long'])
def test_c3_rejects_misaligned_columns(column, change):
    """驗收標準 3：任一輸入過短或過長皆拋 ValueError，不得靜默截斷。"""
    columns = [[0.8, 0.2], [1, 0], ['a', 'b'], ['PA', 'AP']]
    if change == 'short':
        columns[column].pop()
    else:
        columns[column].append(columns[column][0])
    with pytest.raises(ValueError):
        stratify(*columns, threshold=0.5, draws=3)


@pytest.mark.parametrize(
    'scores',
    [
        [0.8, -0.01],
        [0.8, 1.01],
        [0.8, float('nan')],
        [0.8, float('inf')],
        [0.8, float('-inf')],
        [0.8, '0.2'],
        [[0.8], [0.2]],
    ],
)
def test_c3_preserves_t06_score_validation(scores):
    """驗收標準 3：分數須為一維有限機率，未標列也必須先驗證。"""
    with pytest.raises(ValueError):
        stratify(scores, [1, None], ['a', 'b'], ['PA', 'AP'], threshold=0.5, draws=3)


@pytest.mark.parametrize('patients', [['a', 2], ['a', None], [['a'], ['b']]])
def test_c3_preserves_t06_patient_validation(patients):
    """驗收標準 3：病人識別碼須為一維字串序列，不得略過未標列或轉型掩蓋。"""
    with pytest.raises(ValueError):
        stratify([0.8, 0.2], [1, None], patients, ['PA', 'AP'], threshold=0.5, draws=3)


@pytest.mark.parametrize('drains', [[1, 2], [1, -1], [1, 0.5], [1, '0'], [1, float('nan')], [[1], [0]]])
def test_c3_preserves_t06_drain_validation(drains):
    """驗收標準 3：保留 T06 對一維胸管標記及合法值的驗證。"""
    with pytest.raises(ValueError):
        stratify([0.8, 0.2], drains, ['a', 'b'], ['PA', 'AP'], threshold=0.5, draws=3)


@pytest.mark.parametrize('threshold', [-0.01, 1.01, float('nan'), float('inf'), '0.5', None])
@pytest.mark.parametrize('empty', [False, True])
def test_c3_preserves_t06_threshold_validation(threshold, empty):
    """驗收標準 3：固定閾值必須是合法機率，空輸入也不得略過驗證。"""
    columns = ([], [], [], []) if empty else ([0.8], [1], ['a'], ['PA'])
    with pytest.raises(ValueError):
        stratify(*columns, threshold=threshold, draws=3)


@pytest.mark.parametrize('draws', [0, -1, 1.5, True, '3', None])
@pytest.mark.parametrize('empty', [False, True])
def test_c3_preserves_t06_draws_validation(draws, empty):
    """驗收標準 3：重抽次數須為正整數，空輸入與全未標輸入也必須驗證。"""
    columns = ([], [], [], []) if empty else ([0.8], [None], ['a'], ['AP'])
    with pytest.raises(ValueError):
        stratify(*columns, threshold=0.5, draws=draws)


@pytest.mark.parametrize('threshold', [0.0, 1.0])
def test_c3_accepts_t06_probability_boundaries(threshold):
    """驗收標準 3：保留 T06 合法機率和閾值端點，允許一次重抽。"""
    result = stratify([0.0, 1.0], [1, 0], ['p', 'p'], ['PA', 'PA'], threshold=threshold, draws=1)
    _assert_groups(result)
    _assert_tube(
        result['PA']['tube'],
        tube_recall([0.0, 1.0], [1, 0], ['p', 'p'], threshold=threshold, draws=1),
    )
    _assert_median(result['PA'], [0.0, 1.0])
    _assert_pair(result['PA'], 1, -1.0)

def test_c2_asymmetric_patient_means():
    result = stratify([0.1, 0.1, 1.0, 0.0, 0.3, 0.3],
                      [1, 1, 1, 0, 0, 0], ["p"] * 6, ["PA"] * 6,
                      threshold=0.5, draws=3)
    assert result["PA"]["paired_n"] == 1
    assert result["PA"]["paired_mean"] == pytest.approx(0.2, abs=1e-6)
