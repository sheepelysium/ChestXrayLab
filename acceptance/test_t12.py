import numpy as np
import pytest
import torch
from torch import nn

from chestxraylab.cam import predict_with_maps


REQUESTS = [(1, 1), (0, 0), (1, 0), (0, 2), (0, 1)]
EXPECTED_MAPS = {
    (0, 0): [[0, 2], [0, 4]],
    (0, 1): [[3, 0], [6, 0]],
    (0, 2): [[0, 0], [0, 0]],
    (1, 0): [[3, 0], [1, 0]],
    (1, 1): [[0, 3], [1, 6]],
}
EXPECTED_LOGITS = [[0.25, -0.5, -28], [8.25, 19.5, -12]]


def _pixels():
    return torch.tensor(
        [
            [[[1, 3], [2, 5]], [[2, 1], [4, 1]]],
            [[[4, 1], [3, 2]], [[1, 2], [2, 4]]],
        ],
        dtype=torch.float32,
    )


class _SyntheticViT(nn.Module):
    def __init__(self, fault=None):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor([-5.75, 4.5, 0.0]))
        self.norm1 = nn.Identity()
        self.fault = fault
        self.calls = []
        self.error = RuntimeError('合成模型前向失敗')

    def forward(self, pixels):
        self.calls.append(pixels.detach().clone())
        patches = pixels.flatten(2).transpose(1, 2) * self.scale
        cls = pixels.new_tensor([2.0, -1.0]).expand(len(pixels), 1, 2)
        tokens = self.norm1(torch.cat((cls, patches), dim=1))
        if self.fault == 'forward':
            raise self.error
        x, y = tokens[:, 1:].unbind(dim=-1)
        # 三類的 patch 平均梯度分別為 (1,-1)、(-1,2)、(-1,-1)。
        first = 4 * x[:, 0] - 4 * y[:, 1] + 3 * tokens[:, 0, 0]
        second = -4 * x[:, 2] + 8 * y[:, 3] + 5 * tokens[:, 0, 1]
        third = -4 * x[:, 3] - 4 * y[:, 0]
        if self.fault == 'map':
            # 第一列 sqrt(0) 前向有限，導數為正無限大。
            first = first + torch.sqrt(x[:, 0] - 1)
        logits = torch.stack((first, second, third), dim=1) + self.bias
        if isinstance(self.fault, float):
            logits = logits.clone()
            logits[1, 2] = self.fault
        return logits


def _assert_forward(model, pixels):
    assert len(model.calls) == 1
    torch.testing.assert_close(model.calls[0], pixels, atol=0, rtol=0)


def _assert_result(result, logits, requests):
    assert isinstance(result, tuple)
    assert len(result) == 2
    probs, maps = result
    assert isinstance(probs, np.ndarray)
    assert probs.dtype == np.float32
    expected = torch.sigmoid(torch.tensor(logits, dtype=torch.float32)).numpy()
    assert probs.shape == expected.shape
    np.testing.assert_allclose(probs, expected, atol=1e-7, rtol=1e-6)
    assert isinstance(maps, dict)
    assert set(maps) == set(requests)
    for key in maps:
        assert isinstance(key, tuple)
        assert len(key) == 2
        assert all(type(index) is int for index in key)
    return maps


def _assert_map(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.float32
    expected = np.asarray(expected, dtype=np.float32)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def _assert_known_maps(maps):
    for key, value in maps.items():
        _assert_map(value, EXPECTED_MAPS[key])


@pytest.mark.parametrize('requests', [[], [(1, 0)], REQUESTS])
def test_c1_single_image_only_forward_and_batch_order(requests):
    """驗收標準 1：僅傳影像前向一次，保留全批機率原序與指定鍵。"""
    model = _SyntheticViT().eval()
    pixels = _pixels()
    original = pixels.clone()
    layer = model.norm1 if requests else None
    result = predict_with_maps(model, pixels, layer, list(requests))
    _assert_forward(model, original)
    maps = _assert_result(result, EXPECTED_LOGITS, requests)
    _assert_known_maps(maps)


def test_c1_empty_requests_without_layer_or_gradients():
    """驗收標準 1：空請求在無梯度且 layer 為 None 時仍回傳機率與空字典。"""
    model = _SyntheticViT().eval().requires_grad_(False)
    pixels = _pixels()
    with torch.no_grad():
        result = predict_with_maps(model, pixels, None, [])
    _assert_forward(model, _pixels())
    maps = _assert_result(result, EXPECTED_LOGITS, [])
    assert maps == {}


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize('requests', [[], [(0, 0)]])
def test_c1_nonfinite_logits_even_outside_requests(bad, requests):
    """驗收標準 1：全批任一非有限 logit 都須拋出 ValueError。"""
    model = _SyntheticViT(bad).eval()
    pixels = _pixels()
    layer = model.norm1 if requests else None
    with pytest.raises(ValueError):
        predict_with_maps(model, pixels, layer, list(requests))
    _assert_forward(model, _pixels())


def test_c2_raw_logit_gradients_and_patch_layout():
    """驗收標準 2：同圖多類與跨圖共用前向，排除 CLS，依列排列並截斷負值。"""
    model = _SyntheticViT().eval()
    pixels = _pixels()
    result = predict_with_maps(model, pixels, model.norm1, list(REQUESTS))
    _assert_forward(model, _pixels())
    maps = _assert_result(result, EXPECTED_LOGITS, REQUESTS)
    # 手算各格為 ReLU(x-y)、ReLU(-x+2y)、ReLU(-x-y)。
    _assert_known_maps(maps)


class _LowPrecisionViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.Identity()
        self.calls = []

    def forward(self, pixels):
        self.calls.append(pixels.detach().clone())
        patches = pixels.flatten(2).transpose(1, 2)
        cls = pixels.new_full((len(pixels), 1, 1), 9.0)
        tokens = self.norm1(torch.cat((cls, patches), dim=1).to(torch.bfloat16))
        weights = tokens.new_tensor([1.0, 1.0, 1.0, 1.0078125])
        values = tokens[:, 1:, 0] * weights
        return values.sum(dim=1, keepdim=True)


def test_c2_float32_aggregation_under_autocast():
    """驗收標準 2：外側 autocast 下先轉 float32，再平均梯度與聚合特徵。"""
    model = _LowPrecisionViT().eval()
    pixels = torch.tensor([[[[1.5, 2.5], [0.5, 1.0]]]], requires_grad=True)
    original = pixels.detach().clone()
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        result = predict_with_maps(model, pixels, model.norm1, [(0, 0)])
    _assert_forward(model, original)
    # bfloat16 前向總和捨入為 5.5，float32 平均梯度為 1.001953125。
    maps = _assert_result(result, [[5.5]], [(0, 0)])
    _assert_map(
        maps[(0, 0)],
        [[1.5029296875, 2.5048828125], [0.5009765625, 1.001953125]],
    )


def test_c2_nonfinite_map_with_finite_logits():
    """驗收標準 2：即使 logits 有限，非有限熱圖仍須拋出 ValueError。"""
    model = _SyntheticViT('map').eval()
    pixels = _pixels()
    with pytest.raises(ValueError):
        predict_with_maps(model, pixels, model.norm1, [(1, 1), (0, 0)])
    _assert_forward(model, _pixels())


def _hook_state(model):
    return {
        (name, kind): tuple(getattr(module, kind).items())
        for name, module in model.named_modules()
        for kind in (
            '_forward_pre_hooks',
            '_forward_hooks',
            '_backward_pre_hooks',
            '_backward_hooks',
        )
    }


def _tensor_state(tensor):
    grad = None if tensor.grad is None else tensor.grad.detach().clone()
    return tensor.detach().clone(), tensor.requires_grad, grad


def _assert_tensor_unchanged(tensor, state):
    value, requires_grad, grad = state
    torch.testing.assert_close(tensor.detach(), value, atol=0, rtol=0)
    assert tensor.requires_grad is requires_grad
    if grad is None:
        assert tensor.grad is None
    else:
        assert tensor.grad is not None
        torch.testing.assert_close(tensor.grad, grad, atol=0, rtol=0)


@pytest.mark.parametrize('frozen', [True, False])
@pytest.mark.parametrize('input_grad', [False, True])
@pytest.mark.parametrize('fault', [None, float('inf'), 'map', 'forward'])
def test_c3_preserve_state_and_remove_only_own_hooks(frozen, input_grad, fault):
    """驗收標準 3：凍結模型可產圖，成功與各種失敗均保留狀態並清除自身 hook。"""
    model = _SyntheticViT(fault).eval().requires_grad_(not frozen)
    model.scale.grad = torch.tensor(7.25)
    pixels = _pixels().requires_grad_(input_grad)
    if input_grad:
        pixels.grad = torch.full_like(pixels, -3.5)
    original = _tensor_state(pixels)
    parameters = {name: _tensor_state(p) for name, p in model.named_parameters()}
    modes = {name: module.training for name, module in model.named_modules()}
    observed = []

    def observe(module, args, output):
        observed.append(tuple(output.shape))

    handle = model.norm1.register_forward_hook(observe)
    hooks = _hook_state(model)
    try:
        if fault is None:
            result = predict_with_maps(model, pixels, model.norm1, list(REQUESTS))
            maps = _assert_result(result, EXPECTED_LOGITS, REQUESTS)
            _assert_known_maps(maps)
        elif fault == 'forward':
            with pytest.raises(RuntimeError) as caught:
                predict_with_maps(model, pixels, model.norm1, list(REQUESTS))
            assert caught.value is model.error
        else:
            with pytest.raises(ValueError):
                predict_with_maps(model, pixels, model.norm1, list(REQUESTS))
        _assert_forward(model, original[0])
        assert observed == [(2, 5, 2)]
        assert _hook_state(model) == hooks
        assert {name: m.training for name, m in model.named_modules()} == modes
        assert set(dict(model.named_parameters())) == set(parameters)
        for name, parameter in model.named_parameters():
            _assert_tensor_unchanged(parameter, parameters[name])
        _assert_tensor_unchanged(pixels, original)
    finally:
        handle.remove()

def test_c2_use_layer_output_and_native_grid():
    class ShiftScale(nn.Module):
        def forward(self, x):
            return 2 * x + 1

    class PatchModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = ShiftScale()

        def forward(self, x):
            patches = torch.nn.functional.avg_pool2d(x, 2).flatten(2).transpose(1, 2)
            tokens = self.norm1(torch.cat([patches[:, :1], patches], dim=1))
            return tokens[:, 1:].sum(dim=1)

    model = PatchModel().eval()
    pixels = torch.arange(4, dtype=torch.float32).view(1, 1, 2, 2)
    pixels = pixels.repeat_interleave(2, 2).repeat_interleave(2, 3)
    probs, maps = predict_with_maps(model, pixels, model.norm1, [(0, 0)])
    assert maps[0, 0].shape == (2, 2)
    np.testing.assert_allclose(maps[0, 0], [[1, 3], [5, 7]], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(probs, torch.tensor([[16.0]]).sigmoid().numpy(), atol=1e-6)
