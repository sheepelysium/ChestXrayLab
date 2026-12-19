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


_T08_LENGTHS = (1, 2, 3, 5, 7)
_T08_HIT = (512, 512, 1, 1)
_T08_MISS = (0, 0, 10, 10)
_T08_KEYS = (KEY, ('image_a', 'Nodule'), ('image_b', 'Mass'))


def _t08_assert_single(heatmap, candidates, hits):
    actual = pointing_game({KEY: heatmap}, {KEY: candidates})
    _assert_scores(actual, {'Mass': {'hits': hits, 'count': 1, 'rate': float(hits)}})


@pytest.mark.parametrize(
    ('heatmap', 'box', 'hits'),
    [
        (np.array([[0, 0], [0, 9]]), (768, 768, 1, 1), 1),
        (np.array([[0, 0], [0, 9]]), (512, 512, 1, 1), 0),
        (np.array([[0, 0], [0, 9]]), (767, 768, 1, 1), 0),
        (np.array([[0, 0], [0, 9]]), (768, 767, 1, 1), 0),
        (np.array([[0, 0], [0, 9]]), (769, 768, 1, 1), 0),
        (np.array([[0, 0], [0, 9]]), (768, 769, 1, 1), 0),
        (np.array([[1, 2], [3, 4], [5, 9], [6, 7]]), (767, 640, 1, 1), 0),
        (np.array([[1, 2], [3, 4], [5, 9], [6, 7]]), (768, 639, 1, 1), 0),
        (np.array([[-5.0, -4.0, -1.0]]), (853.32, 512, 0.02, 1), 1),
        (np.array([[-5.0, -4.0, -1.0]]), (853, 512, 0.3, 1), 0),
        (np.array([[-5.0, -4.0, -1.0]]), (853.4, 512, 0.6, 1), 0),
        (np.array([[9], [0], [0]]), (512, 170.66, 1, 0.01), 1),
        (np.array([[9], [0], [0]]), (512, 170, 1, 0.6), 0),
        (np.array([[9], [0], [0]]), (512, 170.7, 1, 0.4), 0),
        (np.array([[7.0]]), (511, 512, 1, 1), 0),
        (np.array([[7.0]]), (512, 511, 1, 1), 0),
        (np.array([[7.0]]), (512.01, 512, 1, 1), 0),
        (np.array([[7.0]]), (512, 512.01, 1, 1), 0),
        (np.array([[-8, -2, -2], [-9, -7, -6]]), (512, 256, 1, 1), 1),
        (np.array([[-8, -2, -2], [-9, -7, -6]]), (853.3, 256, 0.1, 1), 0),
        (np.array([[0, 9], [1, 9], [2, 3]]), (768, 170.66, 1, 0.01), 1),
        (np.array([[0, 9], [1, 9], [2, 3]]), (768, 512, 1, 1), 0),
        (np.array([[-9, -8, -7], [-6, -5, -4], [-1, -3, -2]]),
         (170.66, 853.33, 0.01, 0.01), 1),
        (np.array([[-9, -8, -7], [-6, -5, -4], [-1, -3, -2]]),
         (853.33, 170.66, 0.01, 0.01), 0),
    ],
)
def test_c1_precise_maximum_projection(heatmap, box, hits):
    """驗收標準 1：核對整數與負值熱力圖的最大位置、並列順序及非整數中心。"""
    _t08_assert_single(heatmap, [box], hits)


@pytest.mark.parametrize(
    ('box', 'hits'),
    [
        ((768, 630, 10, 20), 1),
        ((758, 640, 20, 10), 1),
        ((758, 630, 10, 20), 0),
        ((758, 630, 20, 10), 0),
        ((768.01, 630, 10, 20), 0),
        ((758, 640.01, 20, 10), 0),
        ((758, 630, 10.01, 20), 1),
        ((758, 630, 20, 10.01), 1),
        ((758, 630, 9.99, 20), 0),
        ((758, 630, 20, 9.99), 0),
    ],
)
def test_c1_rectangular_projection_four_edges(box, hits):
    """驗收標準 1：非方形熱力圖投影至 (768,640)，逐邊檢查左上含與右下不含。"""
    heatmap = np.array([[1, 2], [3, 4], [5, 9], [6, 7]])
    _t08_assert_single(heatmap, [box], hits)


@pytest.mark.parametrize(
    ('length', 'mask'),
    [
        pytest.param(length, mask, id=f'n{length}-hits-{mask:0{length}b}')
        for length in _T08_LENGTHS
        for mask in range(1 << length)
    ],
)
def test_c2_complete_box_hit_positions(length, mask):
    """驗收標準 2：逐一核對各長度的全部未命中、每個唯一命中位置及所有多命中組合。"""
    candidates = [
        (500 - i, 500 - i, 30 + i, 30 + i)
        if mask & (1 << i)
        else (10 * i, 20 * i, 10, 10)
        for i in range(length)
    ]
    _t08_assert_single(np.array([[1.0]]), candidates, int(mask != 0))


def test_c2_third_box_only_exact_example():
    """驗收標準 2：前兩框未命中且只有第三框命中時仍須計一次。"""
    candidates = [(0, 0, 100, 100), (800, 800, 100, 100), (500, 500, 30, 30)]
    _t08_assert_single(np.array([[1.0]]), candidates, 1)


@pytest.mark.parametrize(
    ('mass_a', 'mass_b', 'nodule_a', 'mass_hits', 'nodule_hits'),
    [
        ((256, 256), (768, 256), (256, 768), 2, 1),
        ((768, 256), (256, 256), (256, 768), 0, 1),
        ((256, 768), (768, 256), (256, 256), 1, 0),
        ((256, 256), (256, 768), (768, 256), 1, 0),
        ((256, 768), (256, 256), (768, 256), 0, 0),
    ],
    ids=['all-hit', 'swap-images', 'swap-labels', 'other-key-boxes', 'cyclic-swap'],
)
@pytest.mark.parametrize('reverse_boxes', [False, True])
def test_c2_boxes_are_specific_to_image_and_label(
    mass_a, mass_b, nodule_a, mass_hits, nodule_hits, reverse_boxes
):
    """驗收標準 2：相同影像不同類別與不同影像相同類別均只能使用各自鍵的框。"""
    heatmaps = {
        ('image_b', 'Mass'): np.array([[0, 9], [0, 0]]),
        KEY: np.array([[9, 0], [0, 0]]),
        ('image_a', 'Nodule'): np.array([[0, 0], [9, 0]]),
    }
    boxes = {
        KEY: [(*mass_a, 1, 1)],
        ('image_a', 'Nodule'): [(*nodule_a, 1, 1)],
        ('image_b', 'Mass'): [(*mass_b, 1, 1)],
    }
    if reverse_boxes:
        boxes = dict(reversed(list(boxes.items())))
    _assert_scores(
        pointing_game(heatmaps, boxes),
        {
            'Mass': {'hits': mass_hits, 'count': 2, 'rate': mass_hits / 2},
            'Nodule': {'hits': nodule_hits, 'count': 1, 'rate': float(nodule_hits)},
        },
    )


@pytest.mark.parametrize(
    'extra',
    [
        np.empty((0, 2)), np.empty((2, 0)), np.array(1.0), np.array([1.0]),
        np.ones((1, 1, 1)), np.array([[np.nan]]), np.array([[np.inf]]),
        np.array([[-np.inf]]), np.array([[1 + 2j]]), np.array([['invalid']]),
        [[1.0]],
    ],
    ids=[
        'empty-rows', 'empty-columns', 'scalar', 'vector', 'three-dimensional',
        'nan', 'inf', 'negative-inf', 'complex', 'string', 'nested-list',
    ],
)
@pytest.mark.parametrize('extra_key', [('image_c', 'Mass'), ('image_a', 'Effusion')])
def test_c2_invalid_unannotated_heatmaps_are_ignored(extra, extra_key):
    """驗收標準 2：無標框的錯誤熱力圖不影響已標框類別、命中數與分母。"""
    heatmaps = {
        extra_key: extra,
        KEY: np.array([[1]]),
        ('image_b', 'Mass'): np.array([[1]]),
        ('image_a', 'Nodule'): np.array([[1]]),
    }
    boxes = {
        KEY: [_T08_HIT],
        ('image_b', 'Mass'): [_T08_MISS],
        ('image_a', 'Nodule'): [_T08_HIT],
    }
    _assert_scores(
        pointing_game(heatmaps, boxes),
        {
            'Mass': {'hits': 1, 'count': 2, 'rate': 0.5},
            'Nodule': {'hits': 1, 'count': 1, 'rate': 1.0},
        },
    )


@pytest.mark.parametrize('key_count', [1, 3])
def test_c3_completely_missing_heatmaps(key_count):
    """驗收標準 3：單鍵或多鍵有標框時，完全空的熱力圖字典均須拒絕。"""
    boxes = {key: [(0, 0, 100, 100)] for key in _T08_KEYS[:key_count]}
    with pytest.raises(ValueError):
        pointing_game({}, boxes)


@pytest.mark.parametrize(
    ('key_count', 'position'),
    [(1, 0), (3, 0), (3, 1), (3, 2)],
    ids=['single', 'first', 'middle', 'last'],
)
@pytest.mark.parametrize('problem', ['missing-map', 'empty-box-list'])
@pytest.mark.parametrize('other_box', [_T08_HIT, _T08_MISS], ids=['others-hit', 'others-miss'])
def test_c3_required_key_validation_positions(key_count, position, problem, other_box):
    """驗收標準 3：單鍵及多鍵首中末位置缺少必要熱力圖或框清單為空均須拒絕。"""
    keys = _T08_KEYS[:key_count]
    heatmaps = {key: np.array([[1.0]]) for key in keys}
    boxes = {key: [other_box] for key in keys}
    target = keys[position]
    if problem == 'missing-map':
        del heatmaps[target]
        heatmaps[('image_c', target[1])] = np.array([[1.0]])
        heatmaps[(target[0], 'Effusion')] = np.array([[1.0]])
    else:
        boxes[target] = []
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


@pytest.mark.parametrize(
    ('length', 'position', 'hit_position'),
    [
        pytest.param(
            length, position, hit_position,
            id=f'n{length}-invalid{position}-hit{hit_position}',
        )
        for length in _T08_LENGTHS
        for position in range(length)
        for hit_position in [None, *range(length)]
        if hit_position != position
    ],
)
@pytest.mark.parametrize(
    ('coordinate', 'value'),
    [
        pytest.param(index, value, id=f'{name}-{kind}')
        for index, name in enumerate(('x', 'y', 'width', 'height'))
        for kind, value in [('nan', np.nan), ('inf', np.inf), ('negative-inf', -np.inf)]
    ] + [
        pytest.param(2, 0, id='zero-width'),
        pytest.param(2, -1, id='negative-width'),
        pytest.param(3, 0, id='zero-height'),
        pytest.param(3, -1, id='negative-height'),
    ],
)
def test_c3_invalid_box_at_every_position(length, position, hit_position, coordinate, value):
    """驗收標準 3：任一位置的非有限座標或非正寬高均須拒絕，即使其他框已命中。"""
    invalid = [100, 100, 10, 10]
    invalid[coordinate] = value
    candidates = [_T08_MISS] * length
    if hit_position is not None:
        candidates[hit_position] = _T08_HIT
    candidates[position] = tuple(invalid)
    with pytest.raises(ValueError):
        pointing_game({KEY: np.array([[1.0]])}, {KEY: candidates})


@pytest.mark.parametrize(
    ('heatmap', 'peak', 'wrong'),
    [
        pytest.param(
            np.array([[0.1, 0.9]]),
            (768, 512), (256, 512), id='positive-fractions',
        ),
        pytest.param(
            np.array([[-0.9], [-0.1]]),
            (512, 768), (512, 256), id='negative-fractions',
        ),
        pytest.param(
            np.array([[-8.75, 0.25], [0.875, -0.5]]),
            (256, 768), (256, 256), id='signed-not-absolute',
        ),
        pytest.param(
            np.array([[0.125, 0.875], [0.875, 0.25]]),
            (768, 256), (256, 768), id='fractional-row-major-tie',
        ),
        pytest.param(
            np.array([[0.75, 0.75], [0.125, 0.5]]),
            (256, 256), (768, 256), id='fractional-first-cell-tie',
        ),
        pytest.param(
            np.array([[0.1, 0.2, 0.3], [0.4, 0.95, 0.5], [0.6, 0.7, 0.8]]),
            (512, 512), (170.5, 170.5), id='fractional-center',
        ),
        pytest.param(
            np.array([[0.1, 0.2, 0.3, 0.95], [0.4, 0.5, 0.6, 0.7]]),
            (896, 256), (128, 256), id='fractional-top-right',
        ),
        pytest.param(
            np.array([[-0.8, -0.7], [-0.6, -0.5], [-0.4, -0.3], [-0.2, -0.1]]),
            (768, 896), (256, 128), id='fractional-bottom-right',
        ),
        pytest.param(
            np.array([[2**63 - 2, 2**63 - 1]], dtype=np.int64),
            (768, 512), (256, 512), id='adjacent-int64-maximum',
        ),
    ],
)
def test_c1_preserve_numeric_peak_order(heatmap, peak, wrong):
    """驗收標準 1：依原始數值大小及列優先順序選取峰值，核對正確與錯誤位置。"""
    _t08_assert_single(heatmap.copy(), [(*peak, 1, 1)], 1)
    _t08_assert_single(heatmap.copy(), [(*wrong, 1, 1)], 0)


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
@pytest.mark.parametrize(
    ('base', 'layout', 'peak', 'wrong'),
    [
        pytest.param(
            0.5, [[0, 0], [0, 1]],
            (768, 768), (256, 256), id='positive-bottom-right',
        ),
        pytest.param(
            -0.5, [[0, 0], [1, 0]],
            (256, 768), (256, 256), id='negative-bottom-left',
        ),
        pytest.param(
            0.5, [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
            (512, 512), (170.5, 170.5), id='positive-center',
        ),
        pytest.param(
            -0.5, [[0, 1], [1, 0]],
            (768, 256), (256, 768), id='negative-adjacent-tie',
        ),
    ],
)
def test_c1_adjacent_float_peak_precision(dtype, base, layout, peak, wrong):
    """驗收標準 1：各浮點精度相鄰可表示值須能區分，真正並列時選列優先的第一格。"""
    lower = dtype(base)
    higher = np.nextafter(lower, dtype(1.0))
    heatmap = np.array([lower, higher], dtype=dtype)[np.array(layout)]
    _t08_assert_single(heatmap.copy(), [(*peak, 1, 1)], 1)
    _t08_assert_single(heatmap.copy(), [(*wrong, 1, 1)], 0)


_T08_FULL_FRAME = (0, 0, 1024, 1024)
_T08_MAP_POSITIONS = [(1, 0), (3, 0), (3, 1), (3, 2)]
_T08_POSITION_IDS = ['single', 'first', 'middle', 'last']
_T08_NONFINITE = [('nan', np.nan), ('positive-inf', np.inf), ('negative-inf', -np.inf)]


def _t08_all_hit_scores(key_count):
    if key_count == 1:
        return {'Mass': {'hits': 1, 'count': 1, 'rate': 1.0}}
    return {
        'Mass': {'hits': 2, 'count': 2, 'rate': 1.0},
        'Nodule': {'hits': 1, 'count': 1, 'rate': 1.0},
    }


@pytest.mark.parametrize(
    ('key_count', 'position'), _T08_MAP_POSITIONS, ids=_T08_POSITION_IDS
)
@pytest.mark.parametrize(
    ('invalid', 'valid'),
    [
        pytest.param(np.empty((0, 2)), np.ones((1, 2)), id='empty-rows'),
        pytest.param(np.empty((2, 0)), np.ones((2, 1)), id='empty-columns'),
        pytest.param(np.array(1.0), np.array([[1.0]]), id='scalar'),
        pytest.param(np.array([1.0, 2.0]), np.array([[1.0, 2.0]]), id='one-dimensional'),
        pytest.param(np.ones((1, 2, 3)), np.ones((2, 3)), id='three-dimensional'),
        pytest.param(np.array([[1.0, np.nan]]), np.array([[1.0, 0.0]]), id='nan'),
        pytest.param(np.array([[1.0, np.inf]]), np.array([[1.0, 0.0]]), id='positive-infinity'),
        pytest.param(np.array([[1.0, -np.inf]]), np.array([[1.0, 0.0]]), id='negative-infinity'),
        pytest.param(np.array([[1.0 + 2.0j]]), np.array([[1.0]]), id='complex'),
        pytest.param(np.array([['invalid']]), np.array([[1.0]]), id='non-numeric'),
        pytest.param([[1, 2], [3, 4]], np.array([[1, 2], [3, 4]]), id='nested-list'),
    ],
)
def test_c3_invalid_required_heatmap_at_each_key(key_count, position, invalid, valid):
    """驗收標準 3：十一種無效必要熱力圖在單鍵與多鍵首中末位置均須拒絕。"""
    keys = _T08_KEYS[:key_count]
    target = keys[position]
    heatmaps = {key: valid.copy() for key in keys}
    boxes = {key: [_T08_FULL_FRAME] for key in keys}
    _assert_scores(pointing_game(heatmaps, boxes), _t08_all_hit_scores(key_count))

    heatmaps = {key: valid.copy() for key in keys}
    heatmaps[target] = invalid.copy() if isinstance(invalid, np.ndarray) else [
        row.copy() for row in invalid
    ]
    boxes = {key: [_T08_FULL_FRAME] for key in keys}
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


@pytest.mark.parametrize(
    ('key_count', 'position'), _T08_MAP_POSITIONS, ids=_T08_POSITION_IDS
)
@pytest.mark.parametrize(
    'value', [pytest.param(value, id=name) for name, value in _T08_NONFINITE]
)
@pytest.mark.parametrize(
    ('base', 'cell'),
    [
        pytest.param([[9.0, 0.0]], (0, 1), id='two-cells-last'),
        pytest.param([[0.0, 9.0, 1.0]], (0, 0), id='first'),
        pytest.param([[9.0, 0.0, 1.0]], (0, 1), id='middle'),
        pytest.param([[9.0, 1.0, 0.0]], (0, 2), id='last'),
        pytest.param(
            [[9.0, 1.0, 2.0], [3.0, 0.0, 4.0], [5.0, 6.0, 7.0]],
            (1, 1), id='interior-3x3',
        ),
    ],
)
def test_c3_nonfinite_cell_at_each_required_key(key_count, position, value, base, cell):
    """驗收標準 3：必要熱力圖首中末格及三乘三內部含非有限值均須拒絕。"""
    keys = _T08_KEYS[:key_count]
    heatmaps = {key: np.array(base) for key in keys}
    boxes = {key: [_T08_FULL_FRAME] for key in keys}
    _assert_scores(pointing_game(heatmaps, boxes), _t08_all_hit_scores(key_count))

    heatmaps = {key: np.array(base) for key in keys}
    heatmaps[keys[position]][cell] = value
    boxes = {key: [_T08_FULL_FRAME] for key in keys}
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


@pytest.mark.parametrize('key_position', [0, 1, 2], ids=['first-key', 'middle-key', 'last-key'])
@pytest.mark.parametrize('length', _T08_LENGTHS)
@pytest.mark.parametrize(
    ('coordinate', 'value'),
    [
        pytest.param(index, value, id=f'{name}-{kind}')
        for index, name in enumerate(('x', 'y', 'width', 'height'))
        for kind, value in _T08_NONFINITE
    ] + [
        pytest.param(2, 0, id='zero-width'),
        pytest.param(2, -1, id='negative-width'),
        pytest.param(3, 0, id='zero-height'),
        pytest.param(3, -1, id='negative-height'),
    ],
)
def test_c3_invalid_box_positions_across_keys(key_position, length, coordinate, value):
    """驗收標準 3：多鍵首中末的任一框無效均須拒絕，即使先前已有框命中。"""
    target = _T08_KEYS[key_position]
    valid_box = (100, 100, 10, 10)
    invalid_box = list(valid_box)
    invalid_box[coordinate] = value
    for position in range(length):
        for hit_position in [None, *range(length)]:
            if hit_position == position:
                continue
            candidates = [_T08_MISS] * length
            candidates[position] = valid_box
            if hit_position is not None:
                candidates[hit_position] = _T08_HIT

            heatmaps = {key: np.array([[1.0]]) for key in _T08_KEYS}
            boxes = {key: [_T08_HIT] for key in _T08_KEYS}
            boxes[target] = candidates.copy()
            expected = {
                'Mass': {'hits': 1, 'count': 2, 'rate': 0.5},
                'Nodule': {'hits': 1, 'count': 1, 'rate': 1.0},
            }
            if hit_position is not None:
                expected['Mass'] = {'hits': 2, 'count': 2, 'rate': 1.0}
            if key_position == 1:
                expected = {
                    'Mass': {'hits': 2, 'count': 2, 'rate': 1.0},
                    'Nodule': {
                        'hits': 0 if hit_position is None else 1,
                        'count': 1,
                        'rate': 0.0 if hit_position is None else 1.0,
                    },
                }
            _assert_scores(pointing_game(heatmaps, boxes), expected)

            heatmaps = {key: np.array([[1.0]]) for key in _T08_KEYS}
            boxes = {key: [_T08_HIT] for key in _T08_KEYS}
            candidates[position] = tuple(invalid_box)
            boxes[target] = candidates
            with pytest.raises(ValueError):
                pointing_game(heatmaps, boxes)


@pytest.mark.parametrize('reverse', [False, True], ids=['original', 'reversed'])
def test_c2_mixed_grid_sizes_same_label(reverse):
    """驗收標準 2：同類兩張圖各自按單格與矩形網格中心投影，反轉順序仍全部命中。"""
    first = ('image_a', 'Mass')
    second = ('image_b', 'Mass')
    heatmaps = {
        first: np.array([[1]]),
        second: np.array([[0, 0, 0, 0], [0, 0, 9, 0]]),
    }
    boxes = {
        first: [(512, 512, 1, 1)],
        second: [(640, 768, 1, 1)],
    }
    if reverse:
        heatmaps = dict(reversed(list(heatmaps.items())))
        boxes = dict(reversed(list(boxes.items())))

    _assert_scores(
        pointing_game(heatmaps, boxes),
        {'Mass': {'hits': 2, 'count': 2, 'rate': 1.0}},
    )


@pytest.mark.parametrize('reverse_heatmaps', [False, True])
@pytest.mark.parametrize('reverse_boxes', [False, True])
@pytest.mark.parametrize('include_extra', [False, True])
def test_c2_mixed_rectangular_grids_independent_key_lookup(
    reverse_heatmaps, reverse_boxes, include_extra
):
    """驗收標準 2：混合尺寸逐鍵投影並獨立計分，字典順序與未標註鍵不影響逐類命中率。"""
    mass_a = ('image_a', 'Mass')
    mass_b = ('image_b', 'Mass')
    mass_c = ('image_c', 'Mass')
    nodule_a = ('image_a', 'Nodule')
    nodule_b = ('image_b', 'Nodule')
    nodule_c = ('image_c', 'Nodule')

    heatmaps = {
        mass_a: np.array([[0, 0, 0, 8], [0, 0, 0, 0]]),
        nodule_b: np.array([[0, 0], [0, 7], [0, 0], [0, 0]]),
        mass_c: np.array([[0, 0, 6, 0]]),
        nodule_a: np.array([[0], [0], [9], [0]]),
        mass_b: np.array([[0], [5]]),
        nodule_c: np.array([[4, 0]]),
    }
    boxes = {
        nodule_a: [(512, 640, 1, 1)],
        mass_c: [(896, 256, 1, 1)],
        mass_b: [(512, 768, 1, 1)],
        nodule_c: [(640, 512, 1, 1)],
        mass_a: [(896, 256, 1, 1)],
        nodule_b: [(512, 768, 1, 1)],
    }
    if include_extra:
        heatmaps = {
            ('image_extra', 'Mass'): np.array([[1]]),
            **heatmaps,
            ('image_a', 'Effusion'): np.array([[0, 3, 0], [0, 0, 0]]),
            ('image_extra', 'Nodule'): np.array([[0], [2], [0]]),
        }
    if reverse_heatmaps:
        heatmaps = dict(reversed(list(heatmaps.items())))
    if reverse_boxes:
        boxes = dict(reversed(list(boxes.items())))

    _assert_scores(
        pointing_game(heatmaps, boxes),
        {
            'Mass': {'hits': 2, 'count': 3, 'rate': 2 / 3},
            'Nodule': {'hits': 1, 'count': 3, 'rate': 1 / 3},
        },
    )


@pytest.mark.parametrize(
    ('box', 'hits'),
    [
        ((-1, 0, 600, 600), 1),
        ((500, 500, 525, 525), 1),
        ((0, -1, 600, 600), 1),
        ((-100, -100, 613, 613), 1),
        ((-100, 500, 612, 30), 0),
        ((-100, 500, 612.01, 30), 1),
        ((500, -100, 30, 612), 0),
        ((500, -100, 30, 612.01), 1),
        ((-100, -100, 600, 600), 0),
        ((512, 500, 513, 30), 1),
        ((512.01, 500, 513, 30), 0),
        ((500, 512, 30, 513), 1),
        ((500, 512.01, 30, 513), 0),
        ((900, 900, 200, 200), 0),
        ((-600, -600, 2200, 2200), 1),
    ],
)
def test_c4_partial_overflow_original_coordinates(box, hits):
    """驗收標準 4：部分越界框依原始座標判定命中，保留左上含與右下不含。"""
    _t08_assert_single(np.array([[1.0]]), [box], hits)


@pytest.mark.parametrize(
    'outside',
    [
        (1024, 0, 10, 10),
        (1024, 500, 10, 30),
        (-10, 500, 10, 30),
        (500, -10, 30, 10),
        (500, 1024, 30, 10),
        (1100, 500, 20, 30),
        (-1100, 500, 20, 30),
        (500, -1100, 30, 20),
        (500, 1100, 30, 20),
        (-600, -600, 100, 100),
        (1100, 1100, 100, 100),
    ],
)
def test_c4_fully_outside_counts_as_one_miss(outside):
    """驗收標準 4：完全越界的唯一框在四個方向與角落均保留一筆未命中。"""
    _t08_assert_single(np.array([[1.0]]), [outside], 0)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize(
    'outside',
    [
        (1024, 0, 10, 10),
        (-20, 500, 10, 30),
        (500, -20, 30, 10),
        (500, 1024, 30, 10),
    ],
)
def test_c4_same_label_retains_outside_image_in_denominator(outside, reverse):
    """驗收標準 4：同類一張完全越界與一張命中合計一比二，與鍵順序無關。"""
    other = ('image_b', 'Mass')
    boxes = {KEY: [outside], other: [_T08_HIT]}
    if reverse:
        boxes = dict(reversed(list(boxes.items())))
    heatmaps = {key: np.array([[1.0]]) for key in boxes}
    _assert_scores(
        pointing_game(heatmaps, boxes),
        {'Mass': {'hits': 1, 'count': 2, 'rate': 0.5}},
    )


@pytest.mark.parametrize('reverse', [False, True])
def test_c4_outside_denominators_are_independent_per_label(reverse):
    """驗收標準 4：同圖不同類獨立計分，僅有越界框的類別仍保留分母。"""
    boxes = {
        KEY: [(1024, 0, 10, 10)],
        ('image_b', 'Mass'): [(-1, 0, 600, 600)],
        ('image_a', 'Nodule'): [(500, 500, 525, 525)],
        ('image_b', 'Nodule'): [(-20, 500, 10, 30)],
        ('image_c', 'Nodule'): [(500, -20, 30, 10), (500, 1024, 30, 10)],
        ('image_a', 'Effusion'): [(500, 1024, 30, 10)],
    }
    heatmaps = {key: np.array([[1.0]]) for key in boxes}
    if reverse:
        boxes = dict(reversed(list(boxes.items())))
    _assert_scores(
        pointing_game(heatmaps, boxes),
        {
            'Mass': {'hits': 1, 'count': 2, 'rate': 0.5},
            'Nodule': {'hits': 1, 'count': 3, 'rate': 1 / 3},
            'Effusion': {'hits': 0, 'count': 1, 'rate': 0.0},
        },
    )


@pytest.mark.parametrize(
    'hit',
    [_T08_HIT, (-1, 0, 600, 600), (500, 500, 525, 525)],
    ids=['inside', 'partial-left', 'partial-bottom-right'],
)
@pytest.mark.parametrize(
    'outside',
    [
        (1024, 0, 10, 10),
        (-10, 500, 10, 30),
        (500, -10, 30, 10),
        (500, 1024, 30, 10),
    ],
)
def test_c4_mixed_outside_and_hit_box_order(outside, hit):
    """驗收標準 4：完全越界框與命中框以不同順序共存，任一框命中只計一次。"""
    partial_miss = (-100, 0, 600, 600)
    for candidates in (
        [outside, hit],
        [hit, outside],
        [outside, hit, partial_miss],
        [partial_miss, outside, hit],
        [hit, partial_miss, outside],
        [outside, hit, _T08_HIT],
        [hit, outside, (-1, 0, 600, 600)],
        [(-1, 0, 600, 600), hit, outside],
    ):
        _t08_assert_single(np.array([[1.0]]), candidates, 1)
    for candidates in (
        [outside, partial_miss],
        [partial_miss, outside],
        [outside, _T08_MISS, partial_miss],
    ):
        _t08_assert_single(np.array([[1.0]]), candidates, 0)


@pytest.mark.parametrize(
    ('base', 'base_hits'),
    [
        ((-1, 0, 600, 600), 1),
        ((0, -1, 600, 600), 1),
        ((-1, -1, 600, 600), 1),
        ((-20, -20, 10, 10), 0),
        ((1024, 0, 10, 10), 0),
        ((0, 1024, 10, 10), 0),
    ],
)
@pytest.mark.parametrize(
    ('coordinate', 'value'),
    [
        pytest.param(index, value, id=f'{name}-{kind}')
        for index, name in enumerate(('x', 'y', 'width', 'height'))
        for kind, value in _T08_NONFINITE
    ] + [
        pytest.param(2, 0, id='zero-width'),
        pytest.param(2, -1, id='negative-width'),
        pytest.param(3, 0, id='zero-height'),
        pytest.param(3, -1, id='negative-height'),
    ],
)
def test_c4_overflow_does_not_bypass_box_validation(base, base_hits, coordinate, value):
    """驗收標準 4：負座標或完全越界仍須拒絕非有限值及非正寬高，先命中亦同。"""
    invalid = list(base)
    invalid[coordinate] = value
    invalid = tuple(invalid)
    outside = (1024, 0, 10, 10)
    partial_hit = (-1, 0, 600, 600)
    for prefix, suffix, expected_hits in (
        ([], [], base_hits),
        ([outside], [], base_hits),
        ([], [outside], base_hits),
        ([], [partial_hit, outside], 1),
        ([partial_hit], [outside], 1),
        ([outside, partial_hit], [], 1),
        ([_T08_HIT, outside], [], 1),
    ):
        _t08_assert_single(
            np.array([[1.0]]), [*prefix, base, *suffix], expected_hits
        )
        with pytest.raises(ValueError):
            pointing_game(
                {KEY: np.array([[1.0]])},
                {KEY: [*prefix, invalid, *suffix]},
            )


def test_c2_labels_are_keys():
    """驗收標準 2：同張影像的任意字串類別各自計分。"""
    keys = [('image_a', label) for label in ('A', 'B', 'Effusion', '非預設類別')]
    heatmaps = {key: np.array([[1.0]]) for key in keys}
    boxes = {key: [_T08_MISS if key[1] == 'B' else _T08_HIT] for key in reversed(keys)}
    _assert_scores(pointing_game(heatmaps, boxes), {
        'A': {'hits': 1, 'count': 1, 'rate': 1.0},
        'B': {'hits': 0, 'count': 1, 'rate': 0.0},
        'Effusion': {'hits': 1, 'count': 1, 'rate': 1.0},
        '非預設類別': {'hits': 1, 'count': 1, 'rate': 1.0},
    })


@pytest.mark.parametrize('missing', [0, 1])
@pytest.mark.parametrize('second', [('image_b', 'Mass'), ('image_a', 'Effusion')])
def test_c3_one_missing_without_extra_heatmaps(missing, second):
    """驗收標準 3：僅少一張必要熱力圖且無多餘鍵，缺少首或末鍵都不可計分。"""
    keys = (KEY, second)
    boxes = {key: [_T08_HIT] for key in keys}
    heatmaps = {keys[1 - missing]: np.array([[1.0]])}
    with pytest.raises(ValueError):
        pointing_game(heatmaps, boxes)


@pytest.mark.parametrize(
    ('shape', 'peak', 'box'),
    [
        ((1, 1024), (0, 0), (-9, 500, 10, 30)),
        ((1, 1024), (0, 1023), (1023, 500, 10, 30)),
        ((1024, 1), (0, 0), (500, -9, 30, 10)),
        ((1024, 1), (1023, 0), (500, 1023, 30, 10)),
    ],
)
def test_c4_one_pixel_intersection_at_each_edge(shape, peak, box):
    """驗收標準 4：四邊只剩一像素的交集可命中，移至對側則未命中。"""
    heatmap = np.zeros(shape)
    heatmap[peak] = 1.0
    _t08_assert_single(heatmap, [box], 1)
    _t08_assert_single(np.flip(heatmap).copy(), [box], 0)


@pytest.mark.parametrize(
    'heatmap',
    [
        None, np.empty((0, 1)), np.empty((1, 0)), np.array(1.0),
        np.ones(2), np.ones((1, 1, 1)), np.array([[np.nan]]),
        np.array([[np.inf]]), np.array([[-np.inf]]),
    ],
    ids=['missing', 'no_rows', 'no_columns', 'scalar', '1d', '3d', 'nan', 'inf', 'neg_inf'],
)
def test_c3_outside_box_still_requires_valid_heatmap(heatmap):
    """驗收標準 3：完全越界也不得略過必要的熱力圖及維度與有限性檢查。"""
    maps = {} if heatmap is None else {KEY: heatmap}
    with pytest.raises(ValueError):
        pointing_game(maps, {KEY: [(1500, 1500, 10, 10)]})


def test_c4_outside_box_with_valid_heatmap():
    """驗收標準 4：有效熱力圖搭配相同完全越界框須保留一筆未命中。"""
    _t08_assert_single(np.ones((1, 1)), [(1500, 1500, 10, 10)], 0)


@pytest.mark.parametrize('malformed', [(512, 512, 1), (512, 512, 1, 1, 1)])
@pytest.mark.parametrize('previous_hit', [False, True])
def test_c3_box_requires_exactly_four_fields(malformed, previous_hit):
    """驗收標準 3：三欄或五欄皆不符合框格式，已有命中亦須拒絕。"""
    boxes = [_T08_HIT, malformed] if previous_hit else [malformed]
    with pytest.raises(ValueError):
        pointing_game({KEY: np.ones((1, 1))}, {KEY: boxes})
