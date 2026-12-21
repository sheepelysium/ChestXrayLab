import math
import socket
import urllib.request

import numpy as np
import pytest
import torch
from torch import nn

from chestxraylab.intervention import predict_variants


@pytest.fixture
def images():
    original = np.zeros((3, 15), dtype=np.uint8)
    original[1, :] = 8
    original[1, 1::2] = np.arange(20, 27, dtype=np.uint8)
    groups = {'original': original, 'median': [], 'linear': []}
    # 七個單像素遮罩的外圈中位數為 0，左右插值為 8。
    for column in (1, 3, 5, 7, 9, 11, 13):
        for key, fill in (('median', 0), ('linear', 8)):
            variant = original.copy()
            variant[1, column] = fill
            groups[key].append(variant)
    return groups


def _ordered(images):
    return [images['original'], *images['median'], *images['linear']]


def _chw(image):
    pixels = torch.tensor(image, dtype=torch.float32)
    return torch.stack((pixels + 1, pixels / 2, 30 - pixels))


class _Probe(nn.Module):
    def __init__(self, bad=None):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.125))
        self.weight.grad = torch.tensor(-3.25)
        self.events = []
        self.calls = []
        self.bad = bad

    def transform(self, image):
        assert isinstance(image, np.ndarray)
        assert image.ndim == 2
        self.events.append(('transform', image.copy()))
        return _chw(image)

    def forward(self, image):
        self.events.append(('model', image.detach().clone()))
        self.calls.append((torch.is_inference_mode_enabled(), self.training))
        score = (image[:, 0].sum(dim=(1, 2)) - 252) * self.weight
        logits = torch.stack((score - 2, -score + 0.375, score + 0.625), dim=1)
        logits = logits.to(torch.float16)
        if self.bad is not None:
            call, column, value = self.bad
            if len(self.calls) == call:
                logits[0, column] = value
        return logits


def _snapshot(model, images):
    return (
        model.training,
        model.weight.detach().clone(),
        model.weight.grad.clone(),
        [image.copy() for image in _ordered(images)],
    )


def _assert_unchanged(model, images, before):
    training, weight, gradient, originals = before
    assert model.training is training
    torch.testing.assert_close(model.weight, weight, rtol=0, atol=0)
    assert model.weight.grad is not None
    torch.testing.assert_close(model.weight.grad, gradient, rtol=0, atol=0)
    for actual, expected in zip(_ordered(images), originals, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.fixture(autouse=True)
def _guard_external_operations(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('固定模型推論不得下載、載入正式權重或執行訓練')

    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(urllib.request, 'urlretrieve', forbidden)
    monkeypatch.setattr(torch.hub, 'download_url_to_file', forbidden)
    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', forbidden)
    monkeypatch.setattr(torch, 'load', forbidden)
    monkeypatch.setattr(torch.Tensor, 'backward', forbidden)
    monkeypatch.setattr(torch.autograd, 'backward', forbidden)
    monkeypatch.setattr('chestxraylab.train.fit', forbidden)
    monkeypatch.setattr('chestxraylab.train.train_step', forbidden)
    monkeypatch.setattr('chestxraylab.train_step.train_step', forbidden)


@pytest.mark.parametrize(
    ('split', 'training'),
    [
        ('test', False),
        ('excluded', False),
        ('validation', False),
        ('', False),
        ('train', True),
        ('val', True),
    ],
)
def test_c1_reject_before_transform_or_model(images, split, training):
    """驗收標準 1：非法切分或 training 模型須在任何影像處理與模型呼叫前遭拒。"""
    model = _Probe().train(training)
    before = _snapshot(model, images)
    with pytest.raises(ValueError):
        predict_variants(model, images, model.transform, split=split, class_index=1)
    assert model.events == []
    assert model.calls == []
    _assert_unchanged(model, images, before)


@pytest.mark.parametrize('split', ['train', 'val'])
def test_c1_accept_allowed_splits_in_eval(images, split):
    """驗收標準 1：eval 模型可處理 train 與 val 的完整配對。"""
    model = _Probe().eval()
    result = predict_variants(model, images, model.transform, split=split, class_index=1)
    _assert_predictions(result, images, 1)
    assert len(model.calls) == 15


def _expected(image, index):
    # 由原始像素獨立計算第一通道的總和與指定欄位。
    score = (int(image.sum()) + image.size - 252) / 8
    logit = (score - 2, -score + 0.375, score + 0.625)[index]
    return 1.0 / (1.0 + math.exp(-float(np.float32(np.float16(logit)))))


def _assert_predictions(result, images, index):
    assert isinstance(result, dict)
    assert list(result) == list(images)
    assert type(result['original']) is float
    assert result['original'] == pytest.approx(
        _expected(images['original'], index), abs=1e-6, rel=0
    )
    for key in ('median', 'linear'):
        assert isinstance(result[key], list)
        assert len(result[key]) == 7
        for actual, image in zip(result[key], images[key], strict=True):
            assert type(actual) is float
            assert actual == pytest.approx(_expected(image, index), abs=1e-6, rel=0)


@pytest.mark.parametrize('index', [0, 1, 2])
def test_c2_order_batch_inference_and_probabilities(images, index):
    """驗收標準 2：逐張依序轉換與單張推論，指定欄轉 float32 後取 sigmoid。"""
    model = _Probe().eval()
    source = {key: value.copy() if key == 'original' else [x.copy() for x in value]
              for key, value in images.items()}
    hook_calls = []

    def record_call(module, args, kwargs):
        hook_calls.append((len(args) + len(kwargs), torch.is_inference_mode_enabled()))

    handle = model.register_forward_pre_hook(record_call, with_kwargs=True)
    try:
        result = predict_variants(
            model, images, model.transform, split='val', class_index=index
        )
    finally:
        handle.remove()
    assert hook_calls == [(1, True)] * 15
    assert model.calls == [(True, False)] * 15
    assert len(model.events) == 30
    for position, expected in enumerate(_ordered(source)):
        transform_event, model_event = model.events[2 * position:2 * position + 2]
        assert transform_event[0] == 'transform'
        np.testing.assert_array_equal(transform_event[1], expected, strict=True)
        assert model_event[0] == 'model'
        torch.testing.assert_close(
            model_event[1], _chw(expected).unsqueeze(0), rtol=0, atol=0
        )
    _assert_predictions(result, source, index)


@pytest.mark.parametrize('index', [-1, -3, False, True, 1.0, 1.5, '1', None, 3, 9])
def test_c3_invalid_class_index(images, index):
    """驗收標準 3：拒絕負值、布林、非整數與越界欄位，保留模型及輸入。"""
    model = _Probe().eval()
    before = _snapshot(model, images)
    with pytest.raises(ValueError):
        predict_variants(model, images, model.transform, split='train', class_index=index)
    _assert_unchanged(model, images, before)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
@pytest.mark.parametrize(('call', 'column'), [(1, 1), (6, 0), (15, 2)])
def test_c3_nonfinite_logits(images, call, column, value):
    """驗收標準 3：原圖與兩組變體任一欄出現非有限 logits 均須拒絕。"""
    model = _Probe(bad=(call, column, value)).eval()
    before = _snapshot(model, images)
    with pytest.raises(ValueError):
        predict_variants(model, images, model.transform, split='val', class_index=1)
    assert len(model.calls) >= call
    _assert_unchanged(model, images, before)


@pytest.mark.parametrize('split', ['train', 'val'])
def test_c3_fixed_model_and_inputs(images, split, monkeypatch):
    """驗收標準 3：推論不得訓練、下載、讀取正式權重，且保留權重、模式、梯度與原圖。"""
    model = _Probe().eval()
    before = _snapshot(model, images)
    original_train = model.train

    def guard_mode(mode=True):
        if mode:
            pytest.fail('推論期間不可切換至 training 模式')
        return original_train(mode)

    monkeypatch.setattr(model, 'train', guard_mode)
    result = predict_variants(model, images, model.transform, split=split, class_index=2)
    _assert_unchanged(model, images, before)
    _assert_predictions(result, images, 2)
    assert model.calls == [(True, False)] * 15
