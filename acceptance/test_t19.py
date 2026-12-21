from numbers import Integral, Real

import pytest

from chestxraylab.effects import effects


METHODS = ('median', 'linear')
METRICS = ('drop', 'matched', 'random', 'flip')


@pytest.fixture
def paired_data():
    records = [
        {
            'original': 0.5,
            'median': [0.2, 0.6, 0.0, 0.1, 0.4, 0.6, 0.9],
            'linear': [0.5, 0.1, 0.0, 0.1, 0.2, 0.4, 0.8],
        },
        {
            'original': 1.0,
            'median': [0.5, 0.8, 0.3, 0.6, 0.7, 0.9, 1.0],
            'linear': [0.2, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
        },
        {
            'original': 0.0,
            'median': [0.7, 0.1, 0.0, 0.1, 0.2, 0.3, 0.4],
            'linear': [0.9, 0.4, 0.0, 0.1, 0.3, 0.5, 0.6],
        },
        {
            'original': 0.3,
            'median': [0.4, 0.2, 0.1, 0.4, 0.6, 0.9, 1.0],
            'linear': [0.1, 0.7, 0.0, 0.2, 0.5, 0.8, 1.0],
        },
    ]
    return records, ['Z', 'A', 'M', 'Z']


def _assert_number(actual, expected):
    assert isinstance(actual, Real) and not isinstance(actual, bool)
    assert actual == pytest.approx(expected, abs=1e-6, rel=0)


def _assert_structure(result, draws):
    assert isinstance(result, dict)
    assert set(result) == set(METHODS)
    for method in METHODS:
        assert isinstance(result[method], dict)
        assert set(result[method]) == set(METRICS)
        for metric in METRICS:
            item = result[method][metric]
            assert isinstance(item, dict)
            assert set(item) == {'estimate', 'low', 'high', 'valid'}
            assert isinstance(item['valid'], Integral)
            assert not isinstance(item['valid'], bool)
            assert item['valid'] == draws


def test_c1_patient_weighted_paired_effects(paired_data):
    """驗收標準 1：逐張計算兩法四項效果，再於病人內平均並等權彙總。"""
    records, patients = paired_data
    result = effects(records, patients, threshold=0.5, draws=2)
    _assert_structure(result, 2)
    # 各列依序為 Z、A、M 的手算病人效果，Z 有兩張不相鄰影像。
    expected = {
        'median': {
            'drop': (0.1 + 0.5 - 0.7) / 3,
            'matched': (0.1 + 0.3 - 0.6) / 3,
            'random': (0.2 + 0.2 - 0.5) / 3,
            'flip': 0.5 / 3,
        },
        'linear': {
            'drop': (0.1 + 0.8 - 0.9) / 3,
            'matched': (0.1 - 0.1 - 0.5) / 3,
            'random': (0.1 + 0.4 - 0.6) / 3,
            'flip': 1 / 3,
        },
    }
    for method in METHODS:
        for metric in METRICS:
            _assert_number(result[method][metric]['estimate'], expected[method][metric])


@pytest.mark.parametrize(
    'original, tube, threshold, expected_flip',
    [
        (0.5, 0.49, 0.5, 1),
        (0.8, 0.5, 0.5, 0),
        (0.5, 0.5, 0.5, 0),
        (0.4, 0.1, 0.5, 0),
        (0.9, 0.2, 0.7, 1),
        (0.6, 0.2, 0.7, 0),
        (0.0, 0.0, 0.0, 0),
        (1.0, 0.9, 1.0, 1),
    ],
)
def test_c1_flip_threshold_boundaries(original, tube, threshold, expected_flip):
    """驗收標準 1：原圖達閾值且遮管嚴格低於閾值才計入翻轉。"""
    record = {
        'original': original,
        'median': [tube, 0.8, 0.0, 0.2, 0.3, 0.6, 1.0],
        'linear': [tube, 0.1, 0.1, 0.3, 0.4, 0.5, 0.9],
    }
    result = effects([record], ['P'], threshold=threshold, draws=1)
    _assert_structure(result, 1)
    for method in METHODS:
        for key in ('estimate', 'low', 'high'):
            _assert_number(result[method]['flip'][key], expected_flip)


def test_c2_shared_bootstrap_first_seen_order_and_repeats(paired_data):
    """驗收標準 2：依首次出現順序共同重抽病人，保留重複並線性內插區間。"""
    records, patients = paired_data
    result = effects(records, patients, threshold=0.5, draws=2)
    _assert_structure(result, 2)
    # T05 明訂三位病人的前兩輪索引為 [0, 2, 1]、[1, 1, 2]。
    # 唯一序列 Z、A、M 對應 ZMA、AAM，第二輪 A 必須計入兩次。
    # 每對數字分別為全體點估計（亦為第一輪）與第二輪平均。
    rounds = {
        'median': {
            'drop': (-0.1 / 3, 0.3 / 3),
            'matched': (-0.2 / 3, 0.0),
            'random': (-0.1 / 3, -0.1 / 3),
            'flip': (0.5 / 3, 0.0),
        },
        'linear': {
            'drop': (0.0, 0.7 / 3),
            'matched': (-0.5 / 3, -0.7 / 3),
            'random': (-0.1 / 3, 0.2 / 3),
            'flip': (1 / 3, 2 / 3),
        },
    }
    for method in METHODS:
        for metric in METRICS:
            first, second = rounds[method][metric]
            lower, upper = sorted((first, second))
            item = result[method][metric]
            _assert_number(item['estimate'], first)
            _assert_number(item['low'], 0.975 * lower + 0.025 * upper)
            _assert_number(item['high'], 0.025 * lower + 0.975 * upper)


def test_c2_single_patient_default_draws(paired_data):
    """驗收標準 2：單病人多張影像預設重抽兩千輪，區間等於病人內平均。"""
    records, _ = paired_data
    result = effects([records[0], records[3]], ['Z', 'Z'], threshold=0.5)
    _assert_structure(result, 2000)
    expected = {
        'median': {'drop': 0.1, 'matched': 0.1, 'random': 0.2, 'flip': 0.5},
        'linear': {'drop': 0.1, 'matched': 0.1, 'random': 0.1, 'flip': 0.0},
    }
    for method in METHODS:
        for metric in METRICS:
            for key in ('estimate', 'low', 'high'):
                _assert_number(result[method][metric][key], expected[method][metric])


def test_c2_five_draws_patient_cluster_interval(paired_data):
    """驗收標準 2：兩病人影像數不等時，五輪重抽仍以病人為配對單位。"""
    records, _ = paired_data
    selected = [records[0], records[1], records[3]]
    result = effects(selected, ['Z', 'A', 'Z'], threshold=0.5, draws=5)
    _assert_structure(result, 5)
    # T05 的前四輪各含兩人，第五輪僅抽中 Z 兩次。
    # 五個排序值的百分位位置為 0.1 和 3.9。
    expected = {
        'median': {
            'drop': (0.3, 0.12, 0.3),
            'matched': (0.2, 0.11, 0.2),
            'random': (0.2, 0.2, 0.2),
            'flip': (0.25, 0.25, 0.475),
        },
        'linear': {
            'drop': (0.45, 0.135, 0.45),
            'matched': (0.0, 0.0, 0.09),
            'random': (0.25, 0.115, 0.25),
            'flip': (0.5, 0.05, 0.5),
        },
    }
    for method in METHODS:
        for metric in METRICS:
            item = result[method][metric]
            for key, value in zip(('estimate', 'low', 'high'), expected[method][metric]):
                _assert_number(item[key], value)


def test_c3_empty_records():
    """驗收標準 3：拒絕空資料。"""
    with pytest.raises(ValueError):
        effects([], [], threshold=0.5, draws=2)


@pytest.mark.parametrize('patients', [[], ['Z'], ['Z', 'A', 'M', 'Z', 'B']])
def test_c3_patient_length_mismatch(paired_data, patients):
    """驗收標準 3：病人序列較短或較長均拒絕，不截斷配對。"""
    records, _ = paired_data
    with pytest.raises(ValueError):
        effects(records, patients, threshold=0.5, draws=2)


@pytest.mark.parametrize('invalid', [123, None, False, 1.5])
def test_c3_non_string_patient(paired_data, invalid):
    """驗收標準 3：拒絕混在有效配對中的非字串病人。"""
    records, patients = paired_data
    patients[2] = invalid
    with pytest.raises(ValueError):
        effects(records, patients, threshold=0.5, draws=2)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('size', [0, 6, 8])
def test_c3_variant_count(paired_data, method, size):
    """驗收標準 3：任一方法的變體不足或超過七張均拒絕。"""
    records, patients = paired_data
    records[1][method] = (records[1][method] + [0.4])[:size]
    with pytest.raises(ValueError):
        effects(records, patients, threshold=0.5, draws=2)


INVALID_PROBABILITIES = [float('nan'), float('inf'), float('-inf'), -0.001, 1.001]


@pytest.mark.parametrize('invalid', INVALID_PROBABILITIES)
@pytest.mark.parametrize(
    'field, index',
    [('original', None)] + [(method, i) for method in METHODS for i in range(7)],
)
def test_c3_invalid_probability_preserves_pair_requirement(paired_data, field, index, invalid):
    """驗收標準 3：原圖、遮管、匹配或任一隨機對照機率非法時拒絕整組。"""
    records, patients = paired_data
    # 同一病人仍有另一張有效影像，不能靠刪除異常影像取得結果。
    if index is None:
        records[3][field] = invalid
    else:
        records[3][field][index] = invalid
    with pytest.raises(ValueError):
        effects(records, patients, threshold=0.5, draws=2)


@pytest.mark.parametrize('threshold', INVALID_PROBABILITIES)
def test_c3_invalid_threshold(paired_data, threshold):
    """驗收標準 3：拒絕非有限或超出閉區間的閾值。"""
    records, patients = paired_data
    with pytest.raises(ValueError):
        effects(records, patients, threshold=threshold, draws=2)


@pytest.mark.parametrize('draws', [0, -1, 1.5, True, False, '2', None])
def test_c3_invalid_draws(paired_data, draws):
    """驗收標準 3：沿用 T05，拒絕非正整數及布林重抽次數。"""
    records, patients = paired_data
    with pytest.raises(ValueError):
        effects(records, patients, threshold=0.5, draws=draws)
