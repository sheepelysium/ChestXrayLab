"""T09 有效批次與梯度累積，僅使用合成 CPU 資料。"""

import inspect
import json
from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from chestxraylab import train
from chestxraylab.train_step import train_step


class TinyModel(nn.Module):
    def __init__(self, columns=2):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-0.4, 0.6, 3 * columns).reshape(3, columns))
        self.bias = nn.Parameter(torch.linspace(0.2, -0.3, columns))
        self.frozen = nn.Parameter(torch.tensor([1.0, 0.5, -1.5]), requires_grad=False)
        self.calls = []

    def forward(self, images):
        self.calls.append((self.training, images.detach().clone()))
        return (images.flatten(1) * self.frozen) @ self.weight + self.bias

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def batch():
    images = torch.tensor(
        [[1.0, 2.0, -1.0], [2.0, -1.0, 0.0], [-3.0, 1.0, 2.0],
         [0.5, -2.0, 1.0], [4.0, 3.0, -2.0]],
        dtype=torch.float32,
    ).reshape(5, 3, 1, 1)
    targets = torch.tensor([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0]], dtype=torch.float32)
    return images, targets


def weighted_loss():
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.5, 0.7]))


def check_signature(function):
    parameter = inspect.signature(function).parameters['micro_batch_size']
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None


@pytest.mark.parametrize('size,lengths', [(None, [5]), (1, [1] * 5), (2, [2, 2, 1]),
                                         (3, [3, 2]), (5, [5]), (8, [5])])
def test_c1_full_batch_equivalence(size, lengths):
    """驗收標準 1：依序切分並按實際段長加權，loss 與更新等同整批。"""
    check_signature(train_step)
    images, targets = batch()
    reference = TinyModel()
    expected_loss = weighted_loss()(reference(images), targets)
    expected_loss.backward()
    expected = {
        name: p.detach() - 0.15 * p.grad if p.requires_grad else p.detach().clone()
        for name, p in reference.named_parameters()
    }
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    for p in model.trainable_parameters():
        p.grad = torch.full_like(p, 7.0)
    criterion = weighted_loss()
    observed_targets = []

    def record_targets(module, args):
        observed_targets.append(args[1].detach().clone())

    criterion.register_forward_pre_hook(record_targets)
    result = train_step(
        model, images.clone(), targets.clone(), criterion, optimizer,
        torch.amp.GradScaler('cpu', enabled=False), use_amp=False, micro_batch_size=size,
    )
    assert type(result) is float
    assert result == pytest.approx(expected_loss.item(), abs=1e-6, rel=1e-5)
    assert [len(x) for _, x in model.calls] == lengths
    assert [len(y) for y in observed_targets] == lengths
    torch.testing.assert_close(torch.cat([x for _, x in model.calls]), images, atol=0, rtol=0)
    torch.testing.assert_close(torch.cat(observed_targets), targets, atol=0, rtol=0)
    for name, p in model.named_parameters():
        if name == 'frozen':
            assert not p.requires_grad
            torch.testing.assert_close(p, expected[name], atol=0, rtol=0)
        else:
            torch.testing.assert_close(p, expected[name], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('use_amp', [False, True])
def test_c2_scaler_and_backward_order(monkeypatch, use_amp):
    """驗收標準 2：每批清一次梯度，每段在 autocast 內計算並立即反傳，最後更新一次。"""
    images, targets = batch()
    model = TinyModel()
    criterion = weighted_loss()
    events = []
    contexts = []
    scaled_losses = []
    with torch.no_grad():
        reference = TinyModel()
        expected = [
            weighted_loss()(reference(x), y).item() * len(x) / len(images)
            for x, y in zip(images.split(2), targets.split(2), strict=True)
        ]

    @contextmanager
    def autocast(device_type, dtype=None, enabled=True, cache_enabled=None):
        contexts.append((device_type, enabled))
        try:
            yield
        finally:
            contexts.pop()

    def record_forward(module, args):
        assert contexts and contexts[-1] == ('cpu', use_amp)
        events.append(('forward', len(args[0])))

    def record_loss(module, args):
        assert contexts and contexts[-1] == ('cpu', use_amp)
        events.append(('loss', len(args[1])))

    class RecordingSGD(torch.optim.SGD):
        def zero_grad(self, *args, **kwargs):
            events.append('zero')
            return super().zero_grad(*args, **kwargs)

        def step(self, *args, **kwargs):
            events.append('optimizer_step')
            return super().step(*args, **kwargs)

    class Scaler:
        def scale(self, loss):
            events.append('scale')
            scaled_losses.append(loss.detach().item())
            scaled = loss * 4.0
            scaled.register_hook(lambda grad: events.append('backward'))
            return scaled

        def step(self, opt):
            assert opt is optimizer
            events.append('step')
            for p in model.trainable_parameters():
                p.grad.div_(4.0)
            opt.step()

        def update(self):
            events.append('update')

    optimizer = RecordingSGD(model.parameters(), lr=0.15)
    for p in model.trainable_parameters():
        p.grad = torch.full_like(p, 9.0)
    model.register_forward_pre_hook(record_forward)
    criterion.register_forward_pre_hook(record_loss)
    model.weight.register_hook(lambda grad: events.append('gradient'))
    monkeypatch.setattr(torch, 'autocast', autocast)
    result = train_step(
        model, images, targets, criterion, optimizer, Scaler(),
        use_amp=use_amp, micro_batch_size=2,
    )
    assert type(result) is float
    assert result == pytest.approx(sum(expected), abs=1e-6, rel=1e-5)
    assert scaled_losses == pytest.approx(expected, abs=1e-6, rel=1e-5)
    sequence = ['zero']
    for length in (2, 2, 1):
        sequence.extend([('forward', length), ('loss', length), 'scale', 'backward', 'gradient'])
    assert events == sequence + ['step', 'optimizer_step', 'update']


@pytest.fixture
def isolated_fit(monkeypatch, tmp_path):
    monkeypatch.setattr(train, 'CHECKPOINT_DIR', tmp_path / 'checkpoints')
    monkeypatch.setattr(train, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(train, 'seed_everything', lambda seed: None)
    monkeypatch.setattr(train, 'plot_curves', lambda history, out: None)
    monkeypatch.setattr(train, 'load_normalization', lambda backbone: ([0.0] * 3, [1.0] * 3))
    model = TinyModel(len(train.CLASSES))
    monkeypatch.setattr(train, 'build_linear_probe', lambda backbone: model)
    monkeypatch.setattr(train.AutoModel, 'from_pretrained', Mock(side_effect=AssertionError('禁止下載')))
    return model


class FixedLoader:
    def __init__(self, count, batch_size):
        self.dataset = range(count)
        self.batch_size = batch_size
        self.images = torch.arange(count * 3, dtype=torch.float32).reshape(count, 3, 1, 1) / 20
        self.targets = (torch.arange(count)[:, None] + torch.arange(len(train.CLASSES))) % 2
        self.targets = self.targets.float()

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        return zip(self.images.split(self.batch_size), self.targets.split(self.batch_size), strict=True)


def test_c3_fit_batches_scheduler_and_history(monkeypatch, isolated_fit):
    """驗收標準 3：fit 逐批傳值、維持 loader 與驗證批量、跳過溢位排程並保留舊輸出。"""
    check_signature(train.fit)
    model = isolated_fit
    loader_calls = []
    calls = []
    events = []
    original_step = train.train_step

    def make_loader(split, config, mean, std):
        loader_calls.append((split, config.batch_size))
        return FixedLoader(13 if split == 'train' else 6, config.batch_size)

    class Scaler:
        def __init__(self, *args, **kwargs):
            self.value = 8.0
            self.index = 0

        def get_scale(self):
            return self.value

        def scale(self, loss):
            return loss * self.value

        def step(self, optimizer):
            self.index += 1
            if self.index == 2:
                events.append('overflow')
                return
            for group in optimizer.param_groups:
                for p in group['params']:
                    if p.grad is not None:
                        p.grad.div_(self.value)
            optimizer.step()
            events.append('updated')

        def update(self):
            if self.index == 2:
                self.value /= 2

    class Scheduler:
        def __init__(self, optimizer, T_max):
            self.optimizer = optimizer
            assert T_max == 3

        def step(self):
            events.append('scheduled')

        def get_last_lr(self):
            return [group['lr'] for group in self.optimizer.param_groups]

    def observe_step(*args, **kwargs):
        bound = inspect.signature(original_step).bind(*args, **kwargs)
        calls.append((len(bound.arguments['images']), dict(kwargs)))
        return original_step(*args, **kwargs)

    monkeypatch.setattr(train, 'make_loader', make_loader)
    monkeypatch.setattr(train, 'train_step', observe_step)
    monkeypatch.setattr(torch.amp, 'GradScaler', Scaler)
    monkeypatch.setattr(torch.optim.lr_scheduler, 'CosineAnnealingLR', Scheduler)
    outputs = []
    for name, options in [('split', {'micro_batch_size': 2}), ('legacy', {}),
                          ('explicit_none', {'micro_batch_size': None})]:
        calls.clear()
        events.clear()
        loader_calls.clear()
        model.calls.clear()
        config = train.TrainConfig(name=name, batch_size=5, max_epochs=1, workers=0)
        result = train.fit(config, **options)
        saved = json.loads((train.RUNS_DIR / name / 'history.json').read_text(encoding='utf-8'))
        assert type(result) is dict and type(saved) is dict
        assert saved == json.loads(json.dumps(result))
        assert result['config'] == asdict(config)
        assert 'micro_batch_size' not in result['config']
        assert loader_calls == [('train', 5), ('val', 5)]
        assert [length for length, _ in calls] == [5, 5, 3]
        assert events == ['updated', 'scheduled', 'overflow', 'updated', 'scheduled']
        assert [len(x) for training, x in model.calls if not training] == [5, 1]
        if name == 'split':
            for _, kwargs in calls:
                assert type(kwargs['micro_batch_size']) is int
                assert kwargs['micro_batch_size'] == 2
            assert [len(x) for training, x in model.calls if training] == [2, 2, 1, 2, 2, 1, 2, 1]
            for record in (result, saved):
                assert type(record['micro_batch_size']) is int
                assert record['micro_batch_size'] == 2
        else:
            assert all('micro_batch_size' not in kwargs for _, kwargs in calls)
            assert [len(x) for training, x in model.calls if training] == [5, 5, 3]
            assert 'micro_batch_size' not in result and 'micro_batch_size' not in saved
        outputs.append(result)
    legacy_keys = {
        'config', 'strategy', 'loss', 'pos_weight', 'classes', 'normalization', 'amp_enabled',
        'device', 'trainable_parameters', 'total_parameters', 'train_images', 'val_images',
        'best_epoch', 'best_val_macro_auroc', 'best_metrics', 'best_thresholds',
        'stopped_early', 'history',
    }
    for record in outputs[1:]:
        assert set(record) == legacy_keys
        assert type(record['history']) is list and len(record['history']) == 1
        assert 'micro_batch_size' not in record['history'][0]


INVALID = [True, False, 0, -1, 2.0, 1.5, '2', [], {}]


@pytest.mark.parametrize('value', INVALID)
def test_c4_train_step_rejects_before_mutation(value):
    """驗收標準 4：train_step 在前向、清梯度或更新前拒絕非法分段值。"""
    model = TinyModel()
    images, targets = batch()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    optimizer.zero_grad = Mock(wraps=optimizer.zero_grad)
    optimizer.step = Mock(wraps=optimizer.step)
    scaler = Mock(wraps=torch.amp.GradScaler('cpu', enabled=False))
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    for p in model.trainable_parameters():
        p.grad = torch.full_like(p, 3.0)
    with pytest.raises(ValueError):
        train_step(model, images, targets, weighted_loss(), optimizer, scaler,
                   use_amp=False, micro_batch_size=value)
    assert model.calls == []
    optimizer.zero_grad.assert_not_called()
    optimizer.step.assert_not_called()
    assert scaler.mock_calls == []
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name], atol=0, rtol=0)
        if p.requires_grad:
            torch.testing.assert_close(p.grad, torch.full_like(p, 3.0), atol=0, rtol=0)


def assert_fit_rejected(config, value, model, tmp_path, monkeypatch):
    def synthetic_loader(split, config, mean, std):
        return FixedLoader(6, config.batch_size)

    monkeypatch.setattr(train, 'make_loader', synthetic_loader)
    step = Mock(side_effect=AssertionError('非法設定不得開始訓練'))
    monkeypatch.setattr(train, 'train_step', step)
    for p in model.trainable_parameters():
        p.grad = torch.full_like(p, 5.0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError):
        train.fit(config, micro_batch_size=value)
    assert list(tmp_path.iterdir()) == []
    assert model.calls == []
    step.assert_not_called()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name], atol=0, rtol=0)
        if p.requires_grad:
            torch.testing.assert_close(p.grad, torch.full_like(p, 5.0), atol=0, rtol=0)


@pytest.mark.parametrize('value', INVALID)
def test_c4_fit_rejects_invalid_size(value, isolated_fit, tmp_path, monkeypatch):
    """驗收標準 4：fit 在模型計算、梯度及輸出目錄變動前拒絕非法分段值。"""
    config = train.TrainConfig(name='synthetic', max_epochs=1, workers=0)
    assert_fit_rejected(config, value, isolated_fit, tmp_path, monkeypatch)


@pytest.mark.parametrize('base', ['linear_probe', 'weighted_probe'])
@pytest.mark.parametrize('alias', ['{}', '{}.', '{} ', '{}. .', 'upper', 'mixed'])
def test_c4_fit_protects_reserved_names(base, alias, isolated_fit, tmp_path, monkeypatch):
    """驗收標準 4：兩個正式名稱及其 Windows 大小寫、尾端空格與句點別名均禁止分段。"""
    if alias == 'upper':
        name = base.upper()
    elif alias == 'mixed':
        name = base.title() + ' . '
    else:
        name = alias.format(base)
    config = train.TrainConfig(name=name, weighted=base == 'weighted_probe')
    assert_fit_rejected(config, 2, isolated_fit, tmp_path, monkeypatch)



def test_c2_amp_update_equivalence(monkeypatch):
    """驗收標準 2：模擬四倍 AMP 縮放後，分段更新須等同整批更新。"""
    images, targets = batch()
    reference = TinyModel()
    expected_loss = weighted_loss()(reference(images), targets)
    expected_loss.backward()
    expected = {
        name: p.detach() - 0.15 * p.grad if p.requires_grad else p.detach().clone()
        for name, p in reference.named_parameters()
    }
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)

    @contextmanager
    def autocast(device_type, dtype=None, enabled=True, cache_enabled=None):
        assert device_type == 'cpu'
        assert enabled is True
        yield

    class Scaler:
        def get_scale(self):
            return 4.0

        def scale(self, loss):
            return loss * self.get_scale()

        def step(self, opt):
            assert opt is optimizer
            for p in model.trainable_parameters():
                p.grad.div_(self.get_scale())
            opt.step()

        def update(self):
            pass

    monkeypatch.setattr(torch, 'autocast', autocast)
    result = train_step(
        model, images, targets, weighted_loss(), optimizer, Scaler(),
        use_amp=True, micro_batch_size=2,
    )
    assert result == pytest.approx(expected_loss.item(), abs=1e-6, rel=1e-5)
    assert [len(x) for _, x in model.calls] == [2, 2, 1]
    for name, p in model.named_parameters():
        if name == 'frozen':
            assert not p.requires_grad
            torch.testing.assert_close(p, expected[name], atol=0, rtol=0)
        else:
            torch.testing.assert_close(p, expected[name], atol=1e-6, rtol=1e-5)
