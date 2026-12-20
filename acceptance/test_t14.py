from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from chestxraylab.restore import restore_trainable


class _Affine(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.offset = nn.Parameter(torch.tensor([2.0, -1.0]), requires_grad=False)
        self.register_buffer('shift', torch.tensor([0.5, 1.0]))

    def forward(self, x):
        return x * self.scale + self.offset + self.shift


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def forward(self, x):
        return x @ self.weight.T + self.bias


@pytest.fixture
def case():
    model = nn.Sequential(_Affine(), _Head()).float().cpu()
    model.train()
    model[0].eval()
    history = {
        'classes': ['A', 'B'],
        'config': {'rank': 2, 'options': {'layers': [1, 3]}},
        'best_epoch': 1,
    }
    checkpoint = {
        'classes': ['A', 'B'],
        'config': deepcopy(history['config']),
        'epoch': 1,
        'state': {
            '0.scale': torch.tensor([2.0, -3.0], dtype=torch.float32),
            '1.weight': torch.tensor([[1.0, 2.0], [-2.0, 3.0]], dtype=torch.float32),
            '1.bias': torch.tensor([4.0, -5.0], dtype=torch.float32),
        },
    }
    return model, checkpoint, history


def _snapshot(model):
    return {
        'parameters': {k: p.detach().clone() for k, p in model.named_parameters()},
        'buffers': {k: b.detach().clone() for k, b in model.named_buffers()},
        'grad': {k: p.requires_grad for k, p in model.named_parameters()},
        'modes': {k: m.training for k, m in model.named_modules()},
    }


def _assert_rejected(case):
    model, checkpoint, history = case
    before = _snapshot(model)
    with pytest.raises(ValueError):
        restore_trainable(model, checkpoint, history)
    after = _snapshot(model)
    assert after['grad'] == before['grad']
    assert after['modes'] == before['modes']
    for group in ('parameters', 'buffers'):
        assert after[group].keys() == before[group].keys()
        for name, value in before[group].items():
            torch.testing.assert_close(after[group][name], value, rtol=0, atol=0)


@pytest.mark.parametrize('field', ['classes', 'config', 'epoch', 'state'])
def test_c1_missing_required_field(case, field):
    """驗收標準 1：缺少任一必要欄位時拒絕還原並保留模型狀態。"""
    del case[1][field]
    _assert_rejected(case)


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('classes', ['B', 'A']),
        ('classes', ('A', 'C')),
        ('classes', ['A']),
        ('classes', ['A', 'B', 'C']),
        ('classes', 'AB'),
        ('classes', {'A', 'B'}),
        ('classes', None),
        ('config', {'rank': 2, 'options': {'layers': [1, 4]}}),
        ('config', {'rank': 2}),
        ('config', {'rank': 2, 'options': {'layers': [1, 3]}, 'extra': 1}),
        ('config', None),
        ('epoch', 2),
        ('epoch', True),
        ('epoch', 1.0),
        ('epoch', '1'),
        ('epoch', torch.tensor(1)),
        ('state', None),
        ('state', []),
    ],
)
def test_c1_invalid_metadata_or_state_type(case, field, value):
    """驗收標準 1：拒絕類別內容、順序、設定、epoch 或 state 型別不符。"""
    case[1][field] = value
    _assert_rejected(case)


@pytest.mark.parametrize('container', [list, tuple])
def test_c1_valid_classes_and_extra_fields(case, container):
    """驗收標準 1：接受相符的 list 或 tuple 類別並忽略額外頂層欄位。"""
    model, checkpoint, history = case
    checkpoint['classes'] = container(history['classes'])
    checkpoint['epoch'] = history['best_epoch'] = 7
    checkpoint['extra'] = {'epoch': -1, 'state': None}
    checkpoint['optimizer'] = {'step': 99}
    expected = deepcopy(checkpoint['state'])
    result = restore_trainable(model, checkpoint, history)
    assert isinstance(result, nn.Module)
    assert result is model
    for name, parameter in model.named_parameters():
        if name in expected:
            torch.testing.assert_close(parameter, expected[name], rtol=0, atol=0)


@pytest.mark.parametrize('key', ['0.scale', '1.weight', '1.bias'])
def test_c2_missing_trainable_key(case, key):
    """驗收標準 2：可訓練參數缺鍵時拒絕且不得部分寫入。"""
    del case[1]['state'][key]
    _assert_rejected(case)


@pytest.mark.parametrize('key', ['0.offset', '0.shift', 'unknown.weight'])
def test_c2_extra_state_key(case, key):
    """驗收標準 2：拒絕凍結參數、buffer 與未知的額外鍵。"""
    case[1]['state'][key] = torch.tensor([91.0, 92.0], dtype=torch.float32)
    _assert_rejected(case)


def test_c2_wrong_key_with_same_count(case):
    """驗收標準 2：即使鍵數及形狀相同，名稱集合不符仍須拒絕。"""
    state = case[1]['state']
    state['0.offset'] = state.pop('1.bias')
    _assert_rejected(case)


@pytest.mark.parametrize(
    'invalid',
    [
        pytest.param([4.0, -5.0], id='non-tensor'),
        pytest.param(None, id='none'),
        pytest.param(torch.ones(1, dtype=torch.float32), id='broadcastable-shape'),
        pytest.param(torch.ones(1, 2, dtype=torch.float32), id='wrong-rank'),
        pytest.param(torch.ones(2, dtype=torch.float64), id='float64'),
        pytest.param(torch.ones(2, dtype=torch.float16), id='float16'),
        pytest.param(torch.ones(2, dtype=torch.int64), id='int64'),
        pytest.param(torch.ones(2, dtype=torch.bool), id='bool'),
        pytest.param(torch.ones(2, dtype=torch.float32).to_sparse(), id='sparse'),
        pytest.param(torch.empty(2, device='meta', dtype=torch.float32), id='non-cpu'),
        pytest.param(nn.Parameter(torch.ones(2, dtype=torch.float32)), id='parameter'),
        pytest.param(torch.tensor([4.0, float('nan')], dtype=torch.float32), id='nan'),
        pytest.param(torch.tensor([4.0, float('inf')], dtype=torch.float32), id='inf'),
        pytest.param(torch.tensor([4.0, -float('inf')], dtype=torch.float32), id='negative-inf'),
    ],
)
def test_c2_invalid_last_tensor_is_atomic(case, invalid):
    """驗收標準 2：最後一個張量不合規時拋 ValueError，所有模型狀態維持原樣。"""
    case[1]['state']['1.bias'] = invalid
    _assert_rejected(case)


def test_c2_invalid_middle_tensor(case):
    """驗收標準 2：中間矩陣中的單一非有限值也須拒絕。"""
    case[1]['state']['1.weight'][0, 1] = float('nan')
    _assert_rejected(case)


def test_c2_accept_noncontiguous_strided_tensor(case):
    """驗收標準 2：接受形狀相符、有限且稠密的非連續 strided float32 張量。"""
    model, checkpoint, history = case
    source = torch.tensor([[1.0, -2.0], [2.0, 3.0]], dtype=torch.float32).T
    checkpoint['state']['1.weight'] = source
    expected = source.clone()
    result = restore_trainable(model, checkpoint, history)
    assert isinstance(result, nn.Module)
    assert result is model
    torch.testing.assert_close(model[1].weight, expected, rtol=0, atol=0)


def test_c3_restore_multilayer_model_and_eval(case):
    """驗收標準 3：依名稱複製權重，保留參數物件、凍結值、buffer 和梯度開關並呼叫 eval。"""
    model, checkpoint, history = case
    model.train()
    checkpoint['state'] = dict(reversed(list(checkpoint['state'].items())))
    before = _snapshot(model)
    original = dict(model.named_parameters())
    expected = deepcopy(checkpoint['state'])
    with patch.object(model, 'eval', wraps=model.eval) as eval_call:
        result = restore_trainable(model, checkpoint, history)
    eval_call.assert_called()
    assert isinstance(result, nn.Module)
    assert result is model
    assert all(module.training is False for module in model.modules())
    actual = dict(model.named_parameters())
    assert actual.keys() == original.keys()
    for name, parameter in actual.items():
        assert parameter is original[name]
        assert parameter.requires_grad is before['grad'][name]
        target = expected.get(name, before['parameters'][name])
        torch.testing.assert_close(parameter, target, rtol=0, atol=0)
    buffers = dict(model.named_buffers())
    assert buffers.keys() == before['buffers'].keys()
    for name, value in before['buffers'].items():
        torch.testing.assert_close(buffers[name], value, rtol=0, atol=0)
    inputs = torch.tensor([[1.0, 2.0], [-1.0, 0.0]], dtype=torch.float32)
    expected_output = torch.tensor([[-3.5, -32.0], [4.5, -6.0]], dtype=torch.float32)
    with torch.no_grad():
        output = result(inputs)
    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)


def test_c3_checkpoint_unchanged_and_storage_independent(case):
    """驗收標準 3：保留 checkpoint 內容，模型與來源張量雙向修改互不影響。"""
    model, checkpoint, history = case
    checkpoint['classes'] = tuple(checkpoint['classes'])
    checkpoint['extra'] = {'values': [3, 5]}
    before = deepcopy(checkpoint)
    sources = dict(checkpoint['state'])
    result = restore_trainable(model, checkpoint, history)
    assert isinstance(result, nn.Module)
    assert result is model
    assert checkpoint.keys() == before.keys()
    for key in ('classes', 'config', 'epoch', 'extra'):
        assert type(checkpoint[key]) is type(before[key])
        assert checkpoint[key] == before[key]
    assert isinstance(checkpoint['state'], dict)
    assert checkpoint['state'].keys() == before['state'].keys()
    parameters = dict(model.named_parameters())
    for name, expected in before['state'].items():
        source = checkpoint['state'][name]
        assert type(source) is torch.Tensor
        torch.testing.assert_close(source, expected, rtol=0, atol=0)
        torch.testing.assert_close(sources[name], expected, rtol=0, atol=0)
        torch.testing.assert_close(parameters[name], expected, rtol=0, atol=0)
        for original in sources.values():
            assert parameters[name].untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
    with torch.no_grad():
        for source in sources.values():
            source.add_(100.0)
        for name, expected in before['state'].items():
            torch.testing.assert_close(parameters[name], expected, rtol=0, atol=0)
            parameters[name].sub_(50.0)
        for name, expected in before['state'].items():
            torch.testing.assert_close(sources[name], expected + 100.0, rtol=0, atol=0)
