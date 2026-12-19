import numpy as np
import pytest

from chestxraylab.localization import pointing_game


KEY = ('image_a', 'Mass')


def _assert_scores(actual, expected):
    assert isinstance(actual, dict)
    assert actual.keys() == expected.keys()
    for label, scores in expected.items():
        result = actual[label]
        assert isinstance(result, dict)
        assert result.keys() == scores.keys()
        for field in ('hits', 'count'):
            assert isinstance(result[field], (int, np.integer))
            assert not isinstance(result[field], (bool, np.bool_))
            assert result[field] == scores[field]
        assert isinstance(result['rate'], (float, np.floating))
        assert result['rate'] == pytest.approx(scores['rate'])


@pytest.mark.parametrize(
    ('box', 'hits'),
    [
        ((640, 256, 1, 1), 1),
        ((639, 256, 1, 1), 0),
        ((640, 255, 1, 1), 0),
        ((128, 768, 1, 1), 0),
        ((630, 250, 20, 12), 1),
        ((641, 250, 20, 12), 0),
        ((630, 257, 20, 12), 0),
        ((640, 250, 20, 12), 1),
        ((630, 256, 20, 12), 1),
    ],
)
def test_c1_row_major_tie_and_boundaries(box, hits):
    """驗收標準 1：並列最大值依列優先選取，框左上含、右下不含。"""
    heatmap = np.array([[0, 1, 9, 2], [9, 3, 4, 5]])
    actual = pointing_game({KEY: heatmap}, {KEY: [box]})
    _assert_scores(actual, {'Mass': {'hits': hits, 'count': 1, 'rate': float(hits)}})


@pytest.mark.parametrize(
    ('heatmap', 'box', 'hits'),
    [
        (np.array([[9, 9], [0, 0]]), (256, 256, 1, 1), 1),
        (np.array([[9, 9], [0, 0]]), (768, 256, 1, 1), 0),
        (np.zeros((2, 2)), (256, 256, 1, 1), 1),
        (np.zeros((2, 2)), (768, 768, 1, 1), 0),
    ],
    ids=['same-row-first', 'same-row-last', 'all-zero-first', 'all-zero-last'],
)
def test_c1_same_row_tie_and_all_zero(heatmap, box, hits):
    """驗收標準 1：同列並列最大值與全零熱力圖均選取列優先的第一格最大值。"""
    actual = pointing_game({KEY: heatmap}, {KEY: [box]})
    _assert_scores(actual, {'Mass': {'hits': hits, 'count': 1, 'rate': float(hits)}})


@pytest.mark.parametrize(
    ('heatmap', 'box', 'hits'),
    [
        (np.array([[1, 2], [3, 4], [5, 9], [6, 7]]), (768, 640, 1, 1), 1),
        (np.array([[1, 2], [3, 4], [5, 9], [6, 7]]), (640, 768, 1, 1), 0),
        (np.array([[-5.0, -4.0, -1.0]]), (853.3, 512, 0.1, 1), 1),
        (np.array([[7.0]]), (512, 512, 1, 1), 1),
        (np.array([[7.0]]), (0, 0, 1, 1), 0),
        (np.array([[0, 0], [0, 9]]), (0, 0, 1024, 1024), 1),
        (np.array([[9], [0], [0]]), (511, 170.6, 2, 0.1), 1),
        (np.array([[7.0]]), (500, 512, 30, 0.01), 1),
    ],
)
def test_c1_grid_center_projection(heatmap, box, hits):
    """驗收標準 1：非方形與單格熱力圖按各軸比例投影網格中心。"""
    actual = pointing_game({KEY: heatmap}, {KEY: [box]})
    _assert_scores(actual, {'Mass': {'hits': hits, 'count': 1, 'rate': float(hits)}})


@pytest.mark.parametrize(
    ('reordered', 'nodule_box', 'nodule_hits', 'extra_value'),
    [
        (False, (760, 760, 20, 20), 1, 1),
        (True, (760, 760, 20, 20), 1, 1),
        (False, (250, 250, 20, 20), 0, 1),
        (False, (760, 760, 20, 20), 1, np.nan),
    ],
    ids=['original', 'reordered', 'independent-labels', 'unannotated-nan'],
)
def test_c2_per_label_scores_and_unannotated_heatmaps(
    reordered, nodule_box, nodule_hits, extra_value
):
    """驗收標準 2：逐類計分，任一框命中即算一次，忽略無標框熱力圖。"""
    heatmaps = {
        ('image_a', 'Mass'): np.array([[9, 0], [0, 0]]),
        ('image_b', 'Mass'): np.array([[0, 9], [0, 0]]),
        ('image_a', 'Nodule'): np.array([[0, 0], [0, 9]]),
        ('image_c', 'Mass'): np.array([[1]]),
        ('image_a', 'Effusion'): np.array([[extra_value]]),
    }
    if reordered:
        order = [
            ('image_a', 'Effusion'),
            ('image_a', 'Nodule'),
            ('image_b', 'Mass'),
            ('image_a', 'Mass'),
            ('image_c', 'Mass'),
        ]
        heatmaps = {key: heatmaps[key] for key in order}
    boxes = {
        ('image_a', 'Mass'): [(700, 100, 100, 100), (250, 250, 20, 20)],
        ('image_b', 'Mass'): [(250, 250, 20, 20)],
        ('image_a', 'Nodule'): [nodule_box],
    }
    actual = pointing_game(heatmaps, boxes)
    _assert_scores(
        actual,
        {
            'Mass': {'hits': 1, 'count': 2, 'rate': 0.5},
            'Nodule': {'hits': nodule_hits, 'count': 1, 'rate': float(nodule_hits)},
        },
    )


def test_c2_multiple_images_accumulate_hits_and_fractional_rate():
    """驗收標準 2：同類三張圖命中兩張，累計兩次命中並保留三分之二的命中率。"""
    heatmaps = {
        ('image_a', 'Mass'): np.array([[1.0]]),
        ('image_b', 'Mass'): np.array([[1.0]]),
        ('image_c', 'Mass'): np.array([[1.0]]),
    }
    boxes = {
        ('image_a', 'Mass'): [(500, 500, 30, 30)],
        ('image_b', 'Mass'): [(512, 512, 1, 1)],
        ('image_c', 'Mass'): [(0, 0, 100, 100)],
    }
    actual = pointing_game(heatmaps, boxes)
    _assert_scores(actual, {'Mass': {'hits': 2, 'count': 3, 'rate': 2 / 3}})


def test_c2_multiple_hits_count_once():
    """驗收標準 2：同一鍵多框同時命中仍只計一次。"""
    heatmaps = {KEY: np.array([[1.0]])}
    boxes = {KEY: [(500, 500, 30, 30), (512, 512, 1, 1), (400, 400, 200, 200)]}
    actual = pointing_game(heatmaps, boxes)
    _assert_scores(actual, {'Mass': {'hits': 1, 'count': 1, 'rate': 1.0}})


@pytest.mark.parametrize(
    ('candidates', 'hits'),
    [
        ([(500, 500, 30, 30), (0, 0, 100, 100)], 1),
        ([(0, 0, 100, 100), (500, 500, 30, 30), (800, 800, 100, 100)], 1),
        ([(0, 0, 100, 100), (800, 800, 100, 100)], 0),
    ],
    ids=['first-only', 'middle-only', 'none'],
)
def test_c2_any_box_hit_regardless_of_position(candidates, hits):
    """驗收標準 2：首框或中間框命中均計一次，所有框未命中則計零次。"""
    actual = pointing_game({KEY: np.array([[1.0]])}, {KEY: candidates})
    _assert_scores(actual, {'Mass': {'hits': hits, 'count': 1, 'rate': float(hits)}})


@pytest.mark.parametrize('heatmaps', [{}, {KEY: np.array([[1.0]])}, {KEY: np.array([[np.nan]])}])
def test_c2_empty_boxes(heatmaps):
    """驗收標準 2：空框字典回傳空字典。"""
    _assert_scores(pointing_game(heatmaps, {}), {})


def test_c3_missing_required_heatmap():
    """驗收標準 3：任一有標框的鍵缺少對應熱力圖時拋出 ValueError。"""
    heatmaps = {KEY: np.array([[1.0]]), ('image_b', 'Nodule'): np.array([[1.0]])}
    boxes = {KEY: [(512, 512, 1, 1)], ('image_b', 'Mass'): [(512, 512, 1, 1)]}
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


@pytest.mark.parametrize(
    'invalid',
    [
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.array(1.0),
        np.array([1.0, 2.0]),
        np.ones((1, 2, 3)),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
        np.array([[1.0, -np.inf]]),
        np.array([[1.0 + 2.0j]]),
        np.array([['invalid']]),
        [[1, 2], [3, 4]],
    ],
    ids=[
        'empty-rows', 'empty-columns', 'scalar', 'one-dimensional',
        'three-dimensional', 'nan', 'positive-infinity', 'negative-infinity',
        'complex', 'non-numeric', 'nested-list',
    ],
)
def test_c3_invalid_required_heatmap(invalid):
    """驗收標準 3：有標框的熱力圖須為非空二維有限實數陣列。"""
    other = ('image_b', 'Mass')
    heatmaps = {KEY: np.array([[1.0]]), other: invalid}
    boxes = {KEY: [(512, 512, 1, 1)], other: [(512, 512, 1, 1)]}
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


def test_c3_empty_box_list():
    """驗收標準 3：任一有標框鍵的框清單為空時拋出 ValueError。"""
    other = ('image_b', 'Mass')
    heatmaps = {KEY: np.array([[1.0]]), other: np.array([[1.0]])}
    boxes = {KEY: [(512, 512, 1, 1)], other: []}
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


@pytest.mark.parametrize('coordinate', [0, 1, 2, 3], ids=['x', 'y', 'w', 'h'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('prior_hit', [False, True])
def test_c3_nonfinite_box_coordinate(coordinate, value, prior_hit):
    """驗收標準 3：框的任何座標非有限均須拒絕，前框已命中亦同。"""
    invalid = [100.0, 100.0, 20.0, 20.0]
    invalid[coordinate] = value
    candidates = [(512, 512, 1, 1)] if prior_hit else []
    candidates.append(tuple(invalid))
    with pytest.raises(ValueError):
        pointing_game({KEY: np.array([[1.0]])}, {KEY: candidates})


@pytest.mark.parametrize(
    'invalid',
    [
        (100, 100, 0, 10),
        (100, 100, -1, 10),
        (100, 100, 10, 0),
        (100, 100, 10, -1),
    ],
    ids=['zero-width', 'negative-width', 'zero-height', 'negative-height'],
)
@pytest.mark.parametrize('prior_hit', [False, True])
def test_c3_nonpositive_box_size(invalid, prior_hit):
    """驗收標準 3：框寬高須為正，前框已命中仍須驗證剩餘框。"""
    candidates = [(512, 512, 1, 1)] if prior_hit else []
    candidates.append(invalid)
    with pytest.raises(ValueError):
        pointing_game({KEY: np.array([[1.0]])}, {KEY: candidates})
