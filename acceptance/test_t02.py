import math

import pytest
import torch

from chestxraylab.losses import build_loss


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32])
@pytest.mark.parametrize(
    ('values', 'expected_weights', 'device'),
    [
        pytest.param(
            [[1, 0], [0, 1], [0, 1], [0, 1]],
            [3.0, 1.0 / 3.0],
            'cpu',
            id='two-classes',
        ),
        pytest.param(
            [[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]],
            [3.0, 1.0, 1.0 / 3.0],
            'cpu',
            id='three-classes',
        ),
        pytest.param([[0], [1]], [1.0], 'cpu', id='single-class'),
        pytest.param(
            [[1, 1], [0, 0], [0, 1]],
            [2.0, 0.5],
            'cpu',
            id='three-rows',
        ),
        pytest.param(
            [[1, 0], [1, 1], [0, 0]],
            [0.5, 2.0],
            'cpu',
            id='three-rows-reversed-ratios',
        ),
    ]
    + (
        [
            pytest.param(
                [[1, 0], [0, 1], [0, 1]],
                [2.0, 0.5],
                'cuda:0',
                id='cuda-three-rows',
            )
        ]
        if torch.cuda.is_available()
        else []
    ),
)
def test_c1_weighted_pos_weight(dtype, values, expected_weights, device):
    """驗收標準 1：整數與浮點標籤均能建立同裝置的浮點正類權重向量，且輸入不變。"""
    targets = torch.tensor(values, dtype=dtype, device=device)
    original = targets.clone()

    criterion = build_loss(targets, weighted=True)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    weight = criterion.pos_weight
    assert isinstance(weight, torch.Tensor)
    assert weight.is_floating_point()
    assert weight.device == targets.device
    assert weight.device == torch.device(device)
    assert weight.shape == (len(expected_weights),)
    expected = torch.tensor(expected_weights, dtype=weight.dtype, device=targets.device)
    torch.testing.assert_close(weight, expected)
    assert targets.dtype == original.dtype
    assert targets.device == original.device
    assert targets.shape == original.shape
    assert torch.equal(targets, original)


@pytest.mark.parametrize(
    ('weighted', 'expected_gradient'),
    [
        (True, [-3.0 / 16.0, 1.0 / 16.0]),
        (False, [-1.0 / 16.0, 1.0 / 16.0]),
    ],
)
def test_c2_mean_loss_and_backward(weighted, expected_gradient):
    """驗收標準 2：兩種模式的零 logits 平均損失均為 ln(2)，且反向傳播的首列梯度正確。"""
    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=torch.float32)
    original = targets.clone()
    logits = torch.zeros((4, 2), dtype=torch.float32, requires_grad=True)

    criterion = build_loss(targets, weighted=weighted)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    if not weighted:
        assert criterion.pos_weight is None

    loss = criterion(logits, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log(2.0))
    assert loss.requires_grad

    loss.backward()
    assert isinstance(logits.grad, torch.Tensor)
    torch.testing.assert_close(
        logits.grad[0], torch.tensor(expected_gradient, dtype=logits.dtype)
    )
    assert targets.dtype == original.dtype
    assert targets.device == original.device
    assert torch.equal(targets, original)


def test_c2_unweighted_nonzero_logits():
    """驗收標準 2：無權重模式直接使用正負非零 logits 計算標準平均 BCE。"""
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    original = targets.clone()
    logits = torch.tensor([[2.0, -2.0], [-2.0, 2.0]], dtype=torch.float32)

    criterion = build_loss(targets, weighted=False)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.pos_weight is None

    loss = criterion(logits, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log1p(math.exp(-2.0)))
    _assert_targets_unchanged(targets, original)


def test_c2_weighted_nonzero_logits():
    """驗收標準 2：加權模式直接使用非零 logits，按正類權重計算平均 BCE。"""
    targets = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float32)
    original = targets.clone()
    logits = torch.tensor([[2.0], [0.0], [0.0]], dtype=torch.float32)

    criterion = build_loss(targets, weighted=True)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'

    loss = criterion(logits, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    expected = (2.0 * math.log1p(math.exp(-2.0)) + 2.0 * math.log(2.0)) / 3.0
    assert loss.item() == pytest.approx(expected)
    _assert_targets_unchanged(targets, original)


def _assert_targets_unchanged(targets, original):
    assert targets.shape == original.shape
    assert targets.dtype == original.dtype
    assert targets.device == original.device
    torch.testing.assert_close(targets, original, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize(
    'targets',
    [
        pytest.param(torch.empty((0, 2)), id='empty-rows'),
        pytest.param(torch.empty((2, 0)), id='empty-columns'),
        pytest.param(torch.tensor([0, 1]), id='one-dimensional'),
        pytest.param(torch.tensor([[0, 1], [1, 0], [2, 1]]), id='non-binary-two'),
        pytest.param(
            torch.tensor([[0], [1], [2], [0]]),
            id='non-binary-two-interior-sum',
        ),
        pytest.param(torch.tensor([[0.0, 1.0], [1.0, 0.0], [float('nan'), 1.0]]), id='nan'),
        pytest.param(torch.tensor([[0.0, 1.0], [1.0, 0.0], [float('inf'), 1.0]]), id='positive-infinity'),
        pytest.param(torch.tensor([[0.0, 1.0], [1.0, 0.0], [float('-inf'), 1.0]]), id='negative-infinity'),
        pytest.param(torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 1.0]]), id='non-binary-fraction'),
        pytest.param(torch.tensor([[0, 1], [1, 0], [-1, 1]]), id='non-binary-negative'),
        pytest.param(
            torch.tensor([[0], [1], [-1], [1]]),
            id='non-binary-negative-interior-sum',
        ),
        pytest.param(torch.tensor(1), id='scalar'),
        pytest.param(torch.tensor([[[0, 1], [1, 0]]]), id='three-dimensional'),
    ],
)
def test_c3_reject_invalid_targets(weighted, targets):
    """驗收標準 3：兩種模式均拒絕空矩陣、非二維、非二元及非有限標籤。"""
    targets = targets.clone()
    original = targets.clone()
    with pytest.raises(ValueError):
        build_loss(targets, weighted=weighted)
    _assert_targets_unchanged(targets, original)


_CONSTANT_COLUMN_CASES = [
    pytest.param([[1, 0], [0, 0], [1, 0]], id='all-negative-column'),
    pytest.param([[1, 1], [0, 1], [1, 1]], id='all-positive-column'),
    pytest.param([[0, 1], [0, 0], [0, 1]], id='all-negative-first-column'),
    pytest.param([[1, 1], [1, 0], [1, 1]], id='all-positive-first-column'),
    pytest.param(
        [[1, 0, 0], [0, 0, 1], [1, 0, 1]],
        id='all-negative-middle-column',
    ),
    pytest.param(
        [[1, 1, 0], [0, 1, 1], [1, 1, 1]],
        id='all-positive-middle-column',
    ),
]


@pytest.mark.parametrize('values', _CONSTANT_COLUMN_CASES)
def test_c3_weighted_reject_constant_column(values):
    """驗收標準 3：加權模式遇到任一全陰或全陽欄均拋出 ValueError。"""
    targets = torch.tensor(values)
    original = targets.clone()
    with pytest.raises(ValueError):
        build_loss(targets, weighted=True)
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('values', _CONSTANT_COLUMN_CASES)
def test_c3_unweighted_accept_constant_column(values):
    """驗收標準 3：無權重模式遇到全陰或全陽欄仍可建立標準平均 BCE 損失。"""
    targets = torch.tensor(values)
    original = targets.clone()
    criterion = build_loss(targets, weighted=False)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.pos_weight is None
    assert criterion.reduction == 'mean'
    _assert_targets_unchanged(targets, original)
