import pytest
import torch
from torch import nn

from chestxraylab.bn_study import compare_batches


def _images():
    sample = torch.arange(32, dtype=torch.float32).reshape(32, 1, 1, 1)
    pattern = torch.arange(18, dtype=torch.float32).reshape(1, 3, 2, 3)
    scale = torch.tensor([1.0, -0.5, 0.25]).reshape(1, 3, 1, 1)
    return sample * scale + (sample.remainder(5) + 1) * (pattern - 8) / 8


def _model():
    model = nn.Sequential(
        nn.BatchNorm2d(3, momentum=0.2),
        nn.ReLU(),
        nn.Sequential(nn.BatchNorm2d(3, momentum=0.35)),
        nn.BatchNorm2d(3, track_running_stats=False),
    )
    with torch.no_grad():
        for i, layer in enumerate((model[0], model[2][0]), start=1):
            layer.running_mean.copy_(torch.tensor([2.0, -3.0, 5.0]) * i)
            layer.running_var.copy_(torch.tensor([0.5, 4.0, 9.0]) * i)
            layer.num_batches_tracked.fill_(7 * i)
            layer.weight.copy_(torch.tensor([1.5, -0.75, 2.0]) * i)
            layer.bias.copy_(torch.tensor([-0.5, 1.0, 0.25]) * i)
            layer.weight.grad = torch.full_like(layer.weight, float(i))
    model.eval()
    model[1].train()
    return model


def _state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _assert_equal_tensors(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)


def test_c1_independent_batches_and_preserved_inputs(monkeypatch):
    """驗收標準 1：兩份模型從相同狀態依指定批量前向，保留權重、原模型與影像。"""
    model = _model()
    images = _images()
    original_images = images.clone()
    initial = _state(model)
    modes = {name: layer.training for name, layer in model.named_modules()}
    gradients = {
        name: None if p.grad is None else p.grad.clone()
        for name, p in model.named_parameters()
    }
    requires_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    calls = {}

    def observe(module, args):
        assert module is not model
        assert all(layer.training for layer in module.modules())
        assert not torch.is_grad_enabled()
        if module not in calls:
            _assert_equal_tensors(module.state_dict(), initial)
            calls[module] = []
        _assert_equal_tensors(
            dict(module.named_parameters()),
            {name: initial[name] for name, _ in model.named_parameters()},
        )
        calls[module].append(args[0].detach().clone())

    def forbid_optimizer(*args, **kwargs):
        pytest.fail('BatchNorm 對照不得建立最佳化器')

    monkeypatch.setattr(torch.optim.Optimizer, '__init__', forbid_optimizer)
    model.register_forward_pre_hook(observe)
    with torch.enable_grad():
        compare_batches(model, images)

    assert len(calls) == 2
    assert sorted(len(batches) for batches in calls.values()) == [1, 16]
    for replica, batches in calls.items():
        size = 32 if len(batches) == 1 else 2
        expected = original_images.split(size)
        assert len(batches) == len(expected)
        for actual, reference in zip(batches, expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        _assert_equal_tensors(
            dict(replica.named_parameters()),
            {name: initial[name] for name, _ in model.named_parameters()},
        )

    assert {name: layer.training for name, layer in model.named_modules()} == modes
    _assert_equal_tensors(model.state_dict(), initial)
    assert {name: p.requires_grad for name, p in model.named_parameters()} == requires_grad
    for name, parameter in model.named_parameters():
        if gradients[name] is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
    torch.testing.assert_close(images, original_images, rtol=0, atol=0)


def _reference_statistics(images, batch_size):
    reference = _model().train()
    with torch.no_grad():
        for start in range(0, 32, batch_size):
            reference(images[start : start + batch_size])
    return {
        '0': (reference[0].running_mean, reference[0].running_var),
        '2.0': (reference[2][0].running_mean, reference[2][0].running_var),
    }


def test_c2_named_layers_update_deltas_and_channel_gaps():
    """驗收標準 2：逐層核對追蹤次數增量及最終均值、變異數的通道平均絕對差。"""
    images = _images()
    small = _reference_statistics(images, 2)
    large = _reference_statistics(images, 32)
    result = compare_batches(_model(), images)

    assert isinstance(result, dict)
    assert set(result) == {'0', '2.0'}
    for name in ('0', '2.0'):
        row = result[name]
        assert isinstance(row, dict)
        for key, expected in (('updates_2', 16), ('updates_32', 1)):
            assert type(row[key]) is int
            assert row[key] == expected
        for index, key in enumerate(('mean_gap', 'var_gap')):
            expected = (small[name][index] - large[name][index]).abs().mean().item()
            assert type(row[key]) is float
            assert row[key] == pytest.approx(expected, abs=1e-6, rel=1e-5)


def _assert_rejected_before_forward(model, images):
    calls = []

    def record(module, args):
        calls.append(module)

    for layer in model.modules():
        layer.register_forward_pre_hook(record)
    with pytest.raises(ValueError):
        compare_batches(model, images)
    assert calls == []


@pytest.mark.parametrize(
    'case',
    [
        'non_tensor',
        'non_cpu',
        'float64',
        'integer',
        'rank_three',
        'rank_five',
        'batch_31',
        'batch_33',
        'one_channel',
        'four_channels',
        'zero_height',
        'zero_width',
        'nan',
        'positive_inf',
        'negative_inf',
    ],
)
def test_c3_invalid_images_rejected_before_forward(case):
    """驗收標準 3：型別、裝置、形狀、空間維度或有限性不符時在前向前拒絕。"""
    images = _images()
    if case == 'non_tensor':
        images = images.tolist()
    elif case == 'non_cpu':
        images = torch.empty(images.shape, dtype=torch.float32, device='meta')
    elif case == 'float64':
        images = images.double()
    elif case == 'integer':
        images = images.long()
    elif case == 'rank_three':
        images = images[:, :, 0, :]
    elif case == 'rank_five':
        images = images.unsqueeze(-1)
    elif case == 'batch_31':
        images = images[:-1]
    elif case == 'batch_33':
        images = torch.cat((images, images[:1]))
    elif case == 'one_channel':
        images = images[:, :1]
    elif case == 'four_channels':
        images = torch.cat((images, images[:, :1]), dim=1)
    elif case == 'zero_height':
        images = images[:, :, :0, :]
    elif case == 'zero_width':
        images = images[:, :, :, :0]
    else:
        images[-1, -1, -1, -1] = {
            'nan': float('nan'),
            'positive_inf': float('inf'),
            'negative_inf': float('-inf'),
        }[case]
    _assert_rejected_before_forward(_model(), images)


@pytest.mark.parametrize('untracked', [False, True])
def test_c3_no_comparable_batchnorm_rejected_before_forward(untracked):
    """驗收標準 3：沒有 BatchNorm2d 或僅有未追蹤統計的層時，在前向前拒絕。"""
    model = nn.Sequential(nn.ReLU())
    if untracked:
        model.append(nn.BatchNorm2d(3, track_running_stats=False))
    _assert_rejected_before_forward(model, _images())



@pytest.mark.parametrize(
    'case',
    [
        'non_tensor',
        'non_cpu',
        'wrong_dtype',
        'wrong_rank',
        'wrong_batch',
        'wrong_channels',
        'empty_height',
        'empty_width',
        'nan',
        'infinity',
        'no_batchnorm',
        'untracked_only',
    ],
)
def test_c3_validation_raises_value_error_without_forward(case):
    """驗收標準 3：直接核對輸入拒絕條件及前向執行順序。"""
    model = _model()
    images = _images()
    if case == 'non_tensor':
        images = None
    elif case == 'non_cpu':
        images = torch.empty_like(images, device='meta')
    elif case == 'wrong_dtype':
        images = images.half()
    elif case == 'wrong_rank':
        images = images.flatten(2)
    elif case == 'wrong_batch':
        images = images[:16]
    elif case == 'wrong_channels':
        images = images[:, :2]
    elif case == 'empty_height':
        images = images[:, :, :0, :]
    elif case == 'empty_width':
        images = images[:, :, :, :0]
    elif case == 'nan':
        images[17, 1, 0, 1] = float('nan')
    elif case == 'infinity':
        images[17, 1, 0, 1] = float('inf')
    elif case == 'no_batchnorm':
        model = nn.Sequential(nn.Identity())
    elif case == 'untracked_only':
        model = nn.Sequential(nn.Sequential(nn.BatchNorm2d(3, track_running_stats=False)))

    calls = []

    def record_forward(module, args):
        calls.append(module)

    for layer in model.modules():
        layer.register_forward_pre_hook(record_forward)
    with pytest.raises(ValueError):
        compare_batches(model, images)
    assert calls == []
