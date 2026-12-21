import numpy as np
import pytest

from chestxraylab.tube_masks import checked_mask


IMAGE_ID = 'synthetic_001.png'


def _pattern():
    expected = np.zeros((512, 512), dtype=np.bool_)
    expected[0:137, 73] = True
    expected[136, 73:219] = True
    expected[136:301, 218] = True
    expected[300, 218:512] = True
    expected[419, 0] = True
    expected[511, 367] = True
    return expected


def _assert_result(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.dtype(np.bool_)
    assert result.shape == (512, 512)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('split', ['train', 'val'])
def test_c1_accept_reviewed_matching_keys(split):
    """驗收標準 1：接受 train、val 中已複核且兩鍵相同的遮罩。"""
    expected = _pattern()
    result = checked_mask(IMAGE_ID, split, IMAGE_ID, expected.copy(), reviewed=True)
    _assert_result(result, expected)


@pytest.mark.parametrize('split', ['test', 'excluded', 'unknown', '', None])
def test_c1_reject_other_splits(split):
    """驗收標準 1：拒絕 test 及其他不屬於 train、val 的組別。"""
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, split, IMAGE_ID, _pattern(), reviewed=True)


@pytest.mark.parametrize(
    ('image_id', 'mask_id'),
    [
        (IMAGE_ID, 'synthetic_002.png'),
        (IMAGE_ID, IMAGE_ID + ' '),
        ('', ''),
        (' \t\n', ' \t\n'),
        (None, None),
        (17, 17),
        (b'key', b'key'),
        ('', IMAGE_ID),
        (IMAGE_ID, ''),
        (None, IMAGE_ID),
        (IMAGE_ID, None),
    ],
)
def test_c1_reject_invalid_keys(image_id, mask_id):
    """驗收標準 1：拒絕錯配、空字串、純空白及非字串影像鍵。"""
    with pytest.raises(ValueError):
        checked_mask(image_id, 'train', mask_id, _pattern(), reviewed=True)


@pytest.mark.parametrize('reviewed', [False, None, 0, 1, 'True', np.bool_(True)])
def test_c1_require_python_true(reviewed):
    """驗收標準 1：複核旗標僅接受 Python True，拒絕其他真值與未複核值。"""
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, 'val', IMAGE_ID, _pattern(), reviewed=reviewed)


@pytest.mark.parametrize(
    'dtype',
    [np.bool_, np.uint8, np.uint16, np.uint32, np.uint64,
     np.int8, np.int16, np.int32, np.int64],
)
def test_c2_accept_binary_arrays(dtype):
    """驗收標準 2：接受含前景及背景的 512×512 布林與整數二元陣列。"""
    expected = _pattern()
    mask = expected.astype(dtype)
    result = checked_mask(IMAGE_ID, 'train', IMAGE_ID, mask, reviewed=True)
    _assert_result(result, expected)


@pytest.mark.parametrize('background', [False, True])
def test_c2_accept_single_minority_pixel(background):
    """驗收標準 2：前景或背景僅有一個像素時仍同時具備兩種值。"""
    expected = np.full((512, 512), background, dtype=np.bool_)
    expected[511, 0] = not background
    result = checked_mask(IMAGE_ID, 'val', IMAGE_ID, expected.copy(), reviewed=True)
    _assert_result(result, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, object])
def test_c2_reject_non_integer_dtypes(dtype):
    """驗收標準 2：即使像素皆為 0 或 1，仍拒絕浮點及其他不合法型別。"""
    mask = _pattern().astype(dtype)
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, 'train', IMAGE_ID, mask, reviewed=True)


def test_c2_reject_non_numpy_mask():
    """驗收標準 2：拒絕形狀與數值合法但非 NumPy 陣列的遮罩。"""
    mask = _pattern().tolist()
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, 'val', IMAGE_ID, mask, reviewed=True)


@pytest.mark.parametrize(
    ('dtype', 'invalid_value'),
    [(np.int16, -1), (np.uint8, 2), (np.uint8, 255), (np.int32, 256)],
)
def test_c2_reject_non_binary_pixels(dtype, invalid_value):
    """驗收標準 2：拒絕含單一非二元像素的遮罩，且不得改寫來源。"""
    mask = _pattern().astype(dtype)
    mask[511, 511] = invalid_value
    before = mask.copy()
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, 'val', IMAGE_ID, mask, reviewed=True)
    assert mask.dtype == before.dtype
    np.testing.assert_array_equal(mask, before)


@pytest.mark.parametrize('dtype', [np.bool_, np.uint8])
@pytest.mark.parametrize('value', [0, 1])
def test_c2_reject_uniform_masks(dtype, value):
    """驗收標準 2：拒絕全背景空白遮罩及全前景滿版遮罩。"""
    mask = np.full((512, 512), value, dtype=dtype)
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, 'train', IMAGE_ID, mask, reviewed=True)


@pytest.mark.parametrize(
    'shape',
    [
        (511, 512),
        (513, 512),
        (512, 511),
        (512, 513),
        (256, 1024),
        (512 * 512,),
        (512, 512, 1),
        (1, 512, 512),
        (512, 512, 3),
        (3, 512, 512),
    ],
)
def test_c2_reject_wrong_shape_and_channels(shape):
    """驗收標準 2：拒絕尺寸不符、展平、額外維度及多通道遮罩。"""
    mask = np.zeros(shape, dtype=np.uint8)
    mask.flat[0] = 1
    with pytest.raises(ValueError):
        checked_mask(IMAGE_ID, 'val', IMAGE_ID, mask, reviewed=True)


@pytest.mark.parametrize('dtype', [np.bool_, np.uint8, np.int16])
def test_c3_preserve_coordinates_and_independent_storage(dtype):
    """驗收標準 3：逐像素保留不對稱路徑與四邊座標，回傳獨立布林陣列且不改寫輸入。"""
    expected = _pattern()
    mask = expected.astype(dtype)
    before = mask.copy()

    result = checked_mask(IMAGE_ID, 'val', IMAGE_ID, mask, reviewed=True)

    assert mask.dtype == before.dtype
    assert mask.shape == before.shape
    np.testing.assert_array_equal(mask, before)
    _assert_result(result, expected)
    assert not np.shares_memory(result, mask)

    mask[0, 73] = 0
    mask[42, 401] = 1
    _assert_result(result, expected)

def test_c1_explicit_review_required():
    mask = _pattern()
    with pytest.raises(TypeError):
        checked_mask(IMAGE_ID, "train", IMAGE_ID, mask)
    assert np.array_equal(checked_mask(IMAGE_ID, "train", IMAGE_ID, mask, reviewed=True), mask)
