import numpy as np
import pytest

from chestxraylab.occlusion import variants


# 非對稱遮罩，同一行包含兩段，第二行另有一個像素。
_OFFSETS = ((0, 0), (0, 1), (0, 3), (1, 1))
_POSITIONS = ((3, 3), (0, 0), (6, 6), (0, 1), (2, 6), (6, 0), (1, 2))


def _mask(y, x):
    mask = np.zeros((8, 10), dtype=bool)
    for dy, dx in _OFFSETS:
        mask[y + dy, x + dx] = True
    return mask


def _inputs():
    image = np.array(
        [
            [0, 48, 118, 210, 68, 204, 106, 30, 232, 200],
            [73, 134, 217, 66, 193, 86, 1, 194, 153, 134],
            [146, 220, 60, 178, 62, 224, 152, 102, 74, 68],
            [219, 50, 240, 34, 187, 30, 47, 9, 251, 2],
            [36, 136, 2, 10, 56, 11, 198, 174, 172, 192],
            [109, 222, 101, 2, 181, 126, 93, 82, 93, 126],
            [182, 52, 200, 114, 50, 8, 244, 246, 14, 60],
            [255, 138, 43, 226, 175, 146, 139, 154, 191, 250],
        ],
        dtype=np.uint8,
    )
    masks = [_mask(y, x) for y, x in _POSITIONS]
    return image, masks


def _assert_image(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.uint8
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def _assert_structure(result, image):
    assert isinstance(result, dict)
    assert {'original', 'median', 'linear'} <= result.keys()
    _assert_image(result['original'], image)
    for method in ('median', 'linear'):
        assert isinstance(result[method], list)
        assert len(result[method]) == 7
        for output in result[method]:
            assert isinstance(output, np.ndarray)
            assert output.shape == image.shape
            assert output.dtype == np.uint8


@pytest.mark.parametrize('index', range(7))
@pytest.mark.parametrize('kind', ['empty', 'full', 'shape', 'dtype', 'ndim'])
def test_c1_invalid_mask(index, kind):
    """驗收標準 1：逐一拒絕空、全滿、形狀或型別錯誤的遮罩。"""
    image, masks = _inputs()
    mask = masks[index]
    if kind == 'empty':
        masks[index] = np.zeros_like(mask)
    elif kind == 'full':
        masks[index] = np.ones_like(mask)
    elif kind == 'shape':
        masks[index] = np.pad(mask, ((0, 1), (0, 0)))
    elif kind == 'dtype':
        masks[index] = mask.astype(np.uint8)
    else:
        masks[index] = mask[..., None]
    with pytest.raises(ValueError):
        variants(image, masks[0], masks[1], masks[2:])


@pytest.mark.parametrize('dtype', [np.float32, np.int8, np.uint16, np.bool_])
def test_c1_invalid_image_dtype(dtype):
    """驗收標準 1：灰階影像必須是 uint8。"""
    image, masks = _inputs()
    with pytest.raises(ValueError):
        variants(image.astype(dtype), masks[0], masks[1], masks[2:])


@pytest.mark.parametrize('kind', ['flat', 'channel', 'different_shape', 'all_3d'])
def test_c1_invalid_image_shape(kind):
    """驗收標準 1：影像須為二維，所有遮罩須與影像同形。"""
    image, masks = _inputs()
    if kind == 'flat':
        image = image.ravel()
    elif kind == 'different_shape':
        image = image[:, :-1]
    else:
        image = image[..., None]
        if kind == 'all_3d':
            masks = [mask[..., None] for mask in masks]
    with pytest.raises(ValueError):
        variants(image, masks[0], masks[1], masks[2:])


@pytest.mark.parametrize('count', [0, 4, 6])
def test_c1_random_count(count):
    """驗收標準 1：隨機對照必須恰好五個。"""
    image, masks = _inputs()
    random_masks = (masks[2:] + [_mask(5, 3)])[:count]
    with pytest.raises(ValueError):
        variants(image, masks[0], masks[1], random_masks)


@pytest.mark.parametrize('index', range(1, 7))
@pytest.mark.parametrize('kind', ['deformed', 'clipped', 'wrapped', 'overlap', 'same'])
def test_c1_invalid_translation(index, kind):
    """驗收標準 1：拒絕非平移、裁切、繞回或與胸管交疊的對照。"""
    image, masks = _inputs()
    if kind == 'deformed':
        # 面積與外接框相同，但第二行的相對位置不同。
        bad = _mask(5, 3)
        bad[6, 4] = False
        bad[6, 5] = True
    elif kind == 'clipped':
        # 平移至 (5, 7) 後，右側一個像素落在圖外。
        bad = np.zeros_like(masks[0])
        bad[5, 7:9] = True
        bad[6, 8] = True
    elif kind == 'wrapped':
        # 保留面積的循環位移仍不屬於無裁切平移。
        bad = np.roll(masks[0], shift=(2, 4), axis=(0, 1))
    elif kind == 'overlap':
        bad = _mask(3, 4)
    else:
        bad = masks[0].copy()
    masks[index] = bad
    with pytest.raises(ValueError):
        variants(image, masks[0], masks[1], masks[2:])


@pytest.mark.parametrize(
    ('first', 'second'),
    [(i, j) for i in range(1, 7) for j in range(i + 1, 7)],
)
def test_c1_duplicate_controls(first, second):
    """驗收標準 1：六個對照之間任兩個遮罩內容都不得完全相同。"""
    image, masks = _inputs()
    masks[second] = masks[first].copy()
    with pytest.raises(ValueError):
        variants(image, masks[0], masks[1], masks[2:])


def test_c1_partial_overlap_allowed():
    """驗收標準 1：不同對照可以部分重疊，且可平移至影像邊界。"""
    image, masks = _inputs()
    # matched 位於 (0, 0)，第二個隨機對照位於 (0, 1)。
    result = variants(image, masks[0], masks[1], masks[2:])
    _assert_structure(result, image)
    for index, value in ((1, 118), (3, 134)):
        expected = image.copy()
        expected[masks[index]] = value
        _assert_image(result['median'][index], expected)


def test_c2_result_and_original_copy():
    """驗收標準 2：回傳字典、兩份七張圖列表及獨立的原圖副本。"""
    image, masks = _inputs()
    original = image.copy()
    result = variants(image, masks[0], masks[1], masks[2:])
    _assert_structure(result, original)
    assert not np.shares_memory(result['original'], image)
    result['original'][0, 0] = 255
    _assert_image(image, original)


def test_c2_median_neighborhood_union_and_order():
    """驗收標準 2：按指定順序以遮罩外一像素八鄰域聯集的中位數填充。"""
    image, masks = _inputs()
    source = image.copy()
    saved_masks = [mask.copy() for mask in masks]
    # 各位置的外圈座標只計一次，圖外與遮罩內像素不計。
    # 第五張中位數為 143.5，轉換後為 144。
    expected_values = (102, 118, 126, 134, 144, 175, 134)
    result = variants(image, masks[0], masks[1], masks[2:])
    _assert_structure(result, source)
    for index, (mask, value) in enumerate(zip(saved_masks, expected_values)):
        expected = source.copy()
        expected[mask] = value
        _assert_image(result['median'][index], expected)


def test_c2_linear_segments_boundaries_and_order():
    """驗收標準 2：逐行使用最近左右原值插值，單側沿用，保持七張順序。"""
    image, masks = _inputs()
    source = image.copy()
    # 每列依 _OFFSETS 排列。首張的兩段共用中間未遮像素 30。
    expected_pixels = (
        (170, 100, 20, 10),
        (118, 118, 93, 145),
        (10, 12, 14, 165),
        (70, 140, 207, 100),
        (174, 124, 74, 149),
        (200, 200, 125, 149),
        (154, 173, 97, 61),
    )
    result = variants(image, masks[0], masks[1], masks[2:])
    _assert_structure(result, source)
    for index, ((y, x), values) in enumerate(zip(_POSITIONS, expected_pixels)):
        expected = source.copy()
        for (dy, dx), value in zip(_OFFSETS, values):
            expected[y + dy, x + dx] = value
        _assert_image(result['linear'][index], expected)


def test_c2_full_row_falls_back_to_median():
    """驗收標準 2：整行缺值時使用該遮罩的外圈中位數，含上下邊界。"""
    image = np.array(
        [
            [3, 4],
            [20, 21],
            [9, 10],
            [30, 31],
            [5, 6],
            [80, 81],
            [17, 18],
            [60, 61],
        ],
        dtype=np.uint8,
    )
    source = image.copy()
    rows = (3, 7, 0, 5, 1, 6, 2)
    masks = []
    for row in rows:
        mask = np.zeros_like(image, dtype=bool)
        mask[row, :] = True
        masks.append(mask)
    # 依序取上下相鄰行的聯集中位數，邊界只有一行。
    expected_values = (8, 18, 20, 12, 6, 70, 26)
    result = variants(image, masks[0], masks[1], masks[2:])
    _assert_structure(result, source)
    for method in ('median', 'linear'):
        for index, (row, value) in enumerate(zip(rows, expected_values)):
            expected = source.copy()
            expected[row, :] = value
            _assert_image(result[method][index], expected)


def test_c3_round_to_even_and_original_values():
    """驗收標準 3：依原始值計算，半整數取偶數，結果為 uint8。"""
    image, masks = _inputs()
    source = image.copy()
    result = variants(image, masks[0], masks[1], masks[2:])
    _assert_structure(result, source)
    # 240 到 30 的兩個插值點，另有 19.5 向上及 10.5 向下。
    expected = source.copy()
    expected[3, 3:5] = [170, 100]
    expected[3, 6] = 20
    expected[4, 4] = 10
    _assert_image(result['linear'][0], expected)
    expected = source.copy()
    expected[_mask(2, 6)] = 144
    _assert_image(result['median'][4], expected)


def test_c3_unchanged_inputs_and_unmasked_pixels():
    """驗收標準 3：兩法各圖遮罩外逐像素不變，影像、遮罩及列表內容不變。"""
    image, masks = _inputs()
    source = image.copy()
    saved_masks = [mask.copy() for mask in masks]
    random_masks = masks[2:]
    result = variants(image, masks[0], masks[1], random_masks)
    _assert_structure(result, source)
    _assert_image(image, source)
    assert len(random_masks) == 5
    for actual, expected in zip(masks, saved_masks):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == np.bool_
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(random_masks, saved_masks[2:]):
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == np.bool_
        np.testing.assert_array_equal(actual, expected)
    for method in ('median', 'linear'):
        for output, mask in zip(result[method], saved_masks):
            np.testing.assert_array_equal(output[~mask], source[~mask])
