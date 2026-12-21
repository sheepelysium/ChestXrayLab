from collections.abc import Mapping

import numpy as np
import pytest

from chestxraylab.tube_overlap import overlap


_FIELDS = ('hit', 'energy', 'area', 'enrichment')


def _unpack(result):
    if isinstance(result, Mapping):
        assert set(_FIELDS) <= result.keys()
        return tuple(result[name] for name in _FIELDS)
    if all(hasattr(result, name) for name in _FIELDS):
        return tuple(getattr(result, name) for name in _FIELDS)
    assert isinstance(result, (tuple, list))
    assert len(result) == 4
    return tuple(result)


def _assert_float(actual, expected):
    assert isinstance(actual, (float, np.floating))
    assert actual == pytest.approx(expected, abs=1e-6, rel=0)


def _assert_result(result, expected_hit, expected_energy, expected_area):
    hit, energy, area, enrichment = _unpack(result)
    assert isinstance(hit, (bool, np.bool_))
    assert bool(hit) is expected_hit
    _assert_float(energy, expected_energy)
    _assert_float(area, expected_area)
    _assert_float(enrichment, expected_energy / expected_area)


@pytest.mark.parametrize(
    ('foreground', 'expected_hit'),
    [
        ((1, 6), True),
        ((3, 1), False),
        ((1, 5), False),
        ((0, 6), False),
    ],
)
def test_c1_first_maximum_center_and_area(foreground, expected_hit):
    """驗收標準 1：列優先取首個最大值，依矩形視野比例映射格心並向下取整。"""
    heatmap = np.array([[1, 2, 9], [9, 3, 4]], dtype=np.float32)
    mask = np.zeros((5, 8), dtype=bool)
    mask[foreground] = True
    # 首個最大值 (0, 2) 的格心映射至 (1.25, 20/3)。
    hit, energy, area, enrichment = _unpack(overlap(heatmap, mask))
    assert isinstance(hit, (bool, np.bool_))
    assert bool(hit) is expected_hit
    _assert_float(area, 1 / 40)
    assert isinstance(energy, (float, np.floating))
    assert isinstance(enrichment, (float, np.floating))


def test_c1_center_on_pixel_boundary():
    """驗收標準 1：格心恰在像素邊界時使用向下取整的索引。"""
    heatmap = np.array([[1.0, 3.0]])
    mask = np.zeros((4, 8), dtype=bool)
    mask[2, 6] = True
    _assert_result(overlap(heatmap, mask), True, 3 / 64, 1 / 32)


def test_c1_same_grid():
    """驗收標準 1：同尺寸網格回傳四項指標，面積為前景像素占比。"""
    heatmap = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = np.array([[True, False, False], [False, True, False]])
    _assert_result(overlap(heatmap, mask), False, 6 / 21, 2 / 6)


def test_c2_fractional_intersection_in_both_axes():
    """驗收標準 2：非整除尺寸下，跨越兩軸熱格邊界的單一像素按實際相交面積加權。"""
    heatmap = np.array([[1.0, 3.0, 0.0], [5.0, 7.0, 2.0]])
    mask = np.zeros((5, 7), dtype=bool)
    mask[2, 2] = True
    # 熱格面積為 35/6。像素被 y=5/2、x=7/3 切成四塊，
    # 四格占比分別為 1/35、2/35、1/35、2/35。
    expected_energy = (1 + 3 * 2 + 5 + 7 * 2) / (35 * 18)
    _assert_result(overlap(heatmap, mask), False, expected_energy, 1 / 35)


def test_c2_thin_mask_between_cell_centers():
    """驗收標準 2：一像素寬的細管即使避開所有格心，仍保留跨格能量。"""
    heatmap = np.array([[8, 2, 0], [4, 1, 3]], dtype=np.float32)
    mask = np.zeros((11, 101), dtype=bool)
    mask[:, 33] = True
    # x=101/3 將細管切成 2/3 與 1/3，兩欄熱格占比為 2/101、1/101。
    expected_energy = (2 * (8 + 4) + 2 + 1) / (101 * 18)
    _assert_result(overlap(heatmap, mask), False, expected_energy, 1 / 101)


def test_c2_heatmap_finer_than_mask():
    """驗收標準 2：熱圖比遮罩細時，部分覆蓋的熱格仍按相交面積計算。"""
    heatmap = np.zeros((3, 5), dtype=np.float64)
    heatmap[0, 0] = 2.0
    heatmap[1, 1] = 6.0
    heatmap[2, 4] = 1.0
    mask = np.array([[True, False, False], [False, False, False]])
    # 左上遮罩像素在熱圖座標覆蓋 5/3 × 3/2，三個非零格占比為 1、1/3、0。
    _assert_result(overlap(heatmap, mask), False, 4 / 9, 1 / 6)


@pytest.mark.parametrize('shape', [(2, 3), (7, 4), (1, 1)])
def test_c2_uniform_positive_heatmap(shape):
    """驗收標準 2：均勻正熱圖的能量等於前景面積，富集度為一。"""
    heatmap = np.full(shape, 3.5, dtype=np.float32)
    mask = np.zeros((5, 11), dtype=bool)
    mask[:, 10] = True
    mask[4, 0:3] = True
    _assert_result(overlap(heatmap, mask), False, 8 / 55, 8 / 55)


def test_c2_no_energy_leakage_across_boundary():
    """驗收標準 2：只有相鄰熱格有熱度時，遮罩內不可因插值而出現能量。"""
    heatmap = np.array([[9.0, 0.0]])
    mask = np.zeros((3, 8), dtype=bool)
    mask[:, 4] = True
    _assert_result(overlap(heatmap, mask), False, 0.0, 1 / 8)


def test_c3_zero_heatmap():
    """驗收標準 3：全零熱圖保留前景面積，其餘三項皆為 None。"""
    heatmap = np.zeros((2, 3), dtype=np.float32)
    mask = np.zeros((5, 7), dtype=bool)
    mask[1, 1] = True
    mask[3, 4] = True
    hit, energy, area, enrichment = _unpack(overlap(heatmap, mask))
    assert hit is None
    assert energy is None
    assert enrichment is None
    _assert_float(area, 2 / 35)


@pytest.mark.parametrize(
    'heatmap',
    [
        pytest.param(np.empty((0, 2), dtype=float), id='empty-rows'),
        pytest.param(np.empty((2, 0), dtype=float), id='empty-columns'),
        pytest.param(np.array([1.0, 2.0]), id='one-dimensional'),
        pytest.param(np.ones((1, 2, 2), dtype=float), id='three-dimensional'),
        pytest.param(np.ones((2, 2), dtype=np.int32), id='integer'),
        pytest.param(np.ones((2, 2), dtype=bool), id='boolean'),
        pytest.param(np.ones((2, 2), dtype=np.complex64), id='complex'),
        pytest.param([[1.0, 2.0], [3.0, 4.0]], id='non-numpy'),
        pytest.param(np.array([[1.0, -0.01], [2.0, 3.0]]), id='negative'),
        pytest.param(np.array([[1.0, np.nan], [2.0, 3.0]]), id='nan'),
        pytest.param(np.array([[1.0, np.inf], [2.0, 3.0]]), id='positive-inf'),
        pytest.param(np.array([[1.0, -np.inf], [2.0, 3.0]]), id='negative-inf'),
    ],
)
def test_c3_invalid_heatmap(heatmap):
    """驗收標準 3：空、錯維度、錯型別、負熱度及非有限熱圖皆拋出 ValueError。"""
    mask = np.array([[True, False], [False, False]])
    with pytest.raises(ValueError):
        overlap(heatmap, mask)


@pytest.mark.parametrize(
    'mask',
    [
        pytest.param(np.empty((0, 2), dtype=bool), id='empty-rows'),
        pytest.param(np.empty((2, 0), dtype=bool), id='empty-columns'),
        pytest.param(np.array([True, False]), id='one-dimensional'),
        pytest.param(np.array([[[True, False]]]), id='three-dimensional'),
        pytest.param(np.array([[1, 0], [0, 0]], dtype=np.uint8), id='integer'),
        pytest.param(np.array([[1.0, 0.0], [0.0, 0.0]]), id='floating'),
        pytest.param([[True, False], [False, False]], id='non-numpy'),
        pytest.param(np.zeros((2, 3), dtype=bool), id='no-foreground'),
        pytest.param(np.ones((2, 3), dtype=bool), id='all-foreground'),
    ],
)
def test_c3_invalid_mask(mask):
    """驗收標準 3：空、錯維度、錯型別、無前景及全前景遮罩皆拋出 ValueError。"""
    heatmap = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        overlap(heatmap, mask)


@pytest.mark.parametrize('foreground', [False, True])
def test_c3_zero_heatmap_still_rejects_invalid_mask(foreground):
    """驗收標準 3：全零熱圖仍須拒絕無前景及全前景遮罩。"""
    heatmap = np.zeros((2, 3), dtype=float)
    mask = np.full((3, 5), foreground, dtype=bool)
    with pytest.raises(ValueError):
        overlap(heatmap, mask)
