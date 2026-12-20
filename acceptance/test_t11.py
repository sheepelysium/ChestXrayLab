"""T11 獨立驗證批量與預取控制，僅使用 CPU 合成資料。"""

import inspect
import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

import chestxraylab.train as train


MEAN = [0.1, 0.2, 0.3]
STD = [0.7, 0.8, 0.9]
OPTIONS = ('val_batch_size', 'prefetch_factor')
TOL = {'atol': 1e-6, 'rtol': 1e-5}


def _samples(split):
    values = [-2.0, 0.5, -0.7, 1.2, 3.0, -1.5, 4.0]
    if split == 'train':
        values = [-1.0, 0.2, 1.0, -0.2, 2.0, 0.8, -0.5, 1.5, -2.0, 0.3, 0.7]
    scores = torch.tensor(values, dtype=torch.float32)
    images = scores[:, None, None, None].expand(-1, 3, 2, 2).clone()
    labels = torch.tensor(
        [[int((i + 2 * j) % 5 < 2) for j in range(14)] for i in range(len(values))],
        dtype=torch.float32,
    )
    return images, labels


def _expected():
    images, labels = _samples('val')
    offsets = torch.arange(14, dtype=torch.float32) / 10 - 0.6
    logits = images[:, 0, 0, 0, None] + offsets
    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels).item()
    return loss, logits.sigmoid().numpy(), labels.numpy()


class _FixedScores(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(14))
        self.events = []

    def trainable_parameters(self):
        return self.parameters()

    def forward(self, images):
        self.events.append((self.training, len(images), torch.is_grad_enabled()))
        offsets = torch.arange(14, dtype=images.dtype, device=images.device) / 10 - 0.6
        logits = images[:, 0, 0, 0, None] + offsets
        if self.training:
            return logits + self.bias
        return logits + self.bias * 0


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(train, 'CHECKPOINT_DIR', tmp_path / 'checkpoints')
    monkeypatch.setattr(train, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(train, 'load_normalization', lambda backbone: (MEAN, STD))
    monkeypatch.setattr(train, 'build_transform', lambda **kwargs: None)
    monkeypatch.setattr(train, 'plot_curves', lambda history, out: None)

    def frame(split):
        assert split in ('train', 'val')
        return split

    def dataset(frame, transform):
        images, labels = _samples(frame)
        data = TensorDataset(images, labels)
        data._labels = labels
        return data

    monkeypatch.setattr(train, 'load_split_frame', frame)
    monkeypatch.setattr(train, 'ChestXrayDataset', dataset)
    model = _FixedScores()
    monkeypatch.setattr(train, 'build_linear_probe', lambda backbone: model)
    monkeypatch.setattr(
        train.AutoModel, 'from_pretrained', Mock(side_effect=AssertionError('禁止下載模型'))
    )
    return model


def _check_signature(function):
    params = inspect.signature(function).parameters
    for name in OPTIONS:
        assert name in params
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params[name].default is None


def _check_prediction(probs, labels):
    _, expected_probs, expected_labels = _expected()
    assert isinstance(probs, np.ndarray)
    assert isinstance(labels, np.ndarray)
    assert probs.shape == expected_probs.shape
    assert labels.shape == expected_labels.shape
    np.testing.assert_allclose(probs, expected_probs, **TOL)
    np.testing.assert_array_equal(labels, expected_labels)


@pytest.mark.parametrize('workers', [0, 2])
@pytest.mark.parametrize(
    'options',
    [
        {},
        {'val_batch_size': None, 'prefetch_factor': None},
        {'val_batch_size': 1},
        {'prefetch_factor': 1},
        {'val_batch_size': 3, 'prefetch_factor': 4},
    ],
)
def test_c1_loader_configuration(isolated, monkeypatch, workers, options):
    """驗收標準 1：兩組 loader 維持取樣與尾批規則，僅驗證批量獨立，預取依 worker 設定。"""
    _check_signature(train.make_loader)
    config = train.TrainConfig('loader', batch_size=5, workers=workers, use_amp=False)
    constructor = Mock(wraps=DataLoader)
    monkeypatch.setattr(train, 'DataLoader', constructor)
    for split in ('train', 'val'):
        constructor.reset_mock()
        loader = train.make_loader(split, config, MEAN, STD, **options)
        assert isinstance(loader, DataLoader)
        constructor.assert_called_once()
        bound = inspect.signature(DataLoader).bind(*constructor.call_args.args, **constructor.call_args.kwargs)
        expected_batch = (options.get('val_batch_size') or 5) if split == 'val' else 5
        assert type(loader.batch_size) is int
        assert loader.batch_size == expected_batch
        assert loader.num_workers == workers
        assert loader.drop_last is False
        assert isinstance(loader.sampler, RandomSampler if split == 'train' else SequentialSampler)
        factor = options.get('prefetch_factor')
        if workers and factor is not None:
            assert type(bound.arguments['prefetch_factor']) is int
            assert bound.arguments['prefetch_factor'] == factor
            assert loader.prefetch_factor == factor
        elif not workers:
            assert 'prefetch_factor' not in bound.arguments
            batches = list(loader)
            images, labels = _samples(split)
            assert [len(x) for x, _ in batches] == [
                min(expected_batch, len(images) - i) for i in range(0, len(images), expected_batch)
            ]
            actual_images = torch.cat([x for x, _ in batches])
            actual_labels = torch.cat([y for _, y in batches])
            if split == 'val':
                torch.testing.assert_close(actual_images, images, **TOL)
                torch.testing.assert_close(actual_labels, labels, **TOL)
            else:
                expected_order = images[:, 0, 0, 0].argsort()
                actual_order = actual_images[:, 0, 0, 0].argsort()
                torch.testing.assert_close(actual_images[actual_order], images[expected_order], **TOL)
                torch.testing.assert_close(actual_labels[actual_order], labels[expected_order], **TOL)
        else:
            baseline = DataLoader(loader.dataset, batch_size=5, num_workers=workers)
            assert loader.prefetch_factor == baseline.prefetch_factor


@pytest.mark.parametrize('val_batch_size, sizes', [(3, [3, 3, 1]), (4, [4, 3])])
def test_c1_evaluate_tail_and_order(isolated, val_batch_size, sizes):
    """驗收標準 1：非整除驗證批次不留梯度，依序保留機率與標籤並按樣本加權 loss。"""
    config = train.TrainConfig('evaluate', batch_size=5, workers=0, use_amp=False)
    loader = train.make_loader(
        'val', config, MEAN, STD, val_batch_size=val_batch_size, prefetch_factor=3
    )
    with torch.enable_grad():
        result = train.evaluate(
            isolated, loader, nn.BCEWithLogitsLoss(), torch.device('cpu'), use_amp=False
        )
    assert isinstance(result, tuple) and len(result) == 3
    loss, probs, labels = result
    assert type(loss) is float
    assert loss == pytest.approx(_expected()[0], abs=1e-6, rel=1e-5)
    _check_prediction(probs, labels)
    assert isolated.events == [(False, size, False) for size in sizes]
    assert all(parameter.grad is None for parameter in isolated.parameters())


@pytest.mark.parametrize(
    'options, micro, val_sizes',
    [
        ({}, None, [5, 2]),
        ({'val_batch_size': None, 'prefetch_factor': None}, 2, [5, 2]),
        ({'val_batch_size': 3}, 2, [3, 3, 1]),
        ({'prefetch_factor': 1}, 2, [5, 2]),
        ({'val_batch_size': 3, 'prefetch_factor': 4}, 2, [3, 3, 1]),
        ({'val_batch_size': 1, 'prefetch_factor': 3}, None, [1] * 7),
    ],
)
def test_c2_fit_loader_updates_and_history(isolated, monkeypatch, tmp_path, options, micro, val_sizes):
    """驗收標準 2：fit 傳遞選項、保留有效批量與微批次更新，對齊驗證結果及兩份紀錄。"""
    _check_signature(train.fit)
    config = train.TrainConfig('synthetic', batch_size=5, workers=0, use_amp=False, max_epochs=1)
    assert not set(OPTIONS).intersection(asdict(config))
    real_loader = train.make_loader
    loader_spy = Mock(wraps=real_loader)
    monkeypatch.setattr(train, 'make_loader', loader_spy)
    step_spy = Mock(wraps=train.train_step)
    monkeypatch.setattr(train, 'train_step', step_spy)
    summary_spy = Mock(wraps=train.summarize)
    monkeypatch.setattr(train, 'summarize', summary_spy)
    threshold_spy = Mock(wraps=train.validation_thresholds)
    monkeypatch.setattr(train, 'validation_thresholds', threshold_spy)
    original_adamw = torch.optim.AdamW

    class ObservedAdamW(original_adamw):
        def step(self, *args, **kwargs):
            isolated.events.append('update')
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, 'AdamW', ObservedAdamW)
    kwargs = dict(options)
    if micro is not None:
        kwargs['micro_batch_size'] = micro
    result = train.fit(config, **kwargs)
    assert isinstance(result, dict)
    active = {key: value for key, value in options.items() if value is not None}
    assert loader_spy.call_count == 2
    calls = {}
    for call in loader_spy.call_args_list:
        bound = inspect.signature(real_loader).bind(*call.args, **call.kwargs)
        split = bound.arguments['split']
        assert split not in calls
        calls[split] = bound.arguments
        assert bound.arguments['config'] == config
        if not active:
            assert call.args == (split, config, MEAN, STD)
            assert call.kwargs == {}
        else:
            for key in OPTIONS:
                assert bound.arguments.get(key) == active.get(key)
                if key in active:
                    assert type(bound.arguments[key]) is int
    assert set(calls) == {'train', 'val'}
    assert step_spy.call_count == 3
    assert [len(call.args[1]) for call in step_spy.call_args_list] == [5, 5, 1]
    assert [call.kwargs.get('micro_batch_size') for call in step_spy.call_args_list] == [micro] * 3
    expected_events = []
    for batch in (5, 5, 1):
        segment = micro or batch
        expected_events.extend(
            (True, min(segment, batch - start), True) for start in range(0, batch, segment)
        )
        expected_events.append('update')
    expected_events.extend((False, size, False) for size in val_sizes)
    assert isolated.events == expected_events
    for spy in (summary_spy, threshold_spy):
        spy.assert_called_once()
        labels, probs = spy.call_args.args
        _check_prediction(probs, labels)
    saved_probs = np.load(tmp_path / 'checkpoints' / config.name / 'val_probs.npy', allow_pickle=False)
    assert isinstance(saved_probs, np.ndarray)
    np.testing.assert_allclose(saved_probs, _expected()[1], **TOL)
    history_path = tmp_path / 'runs' / config.name / 'history.json'
    stored = json.loads(history_path.read_text(encoding='utf-8'))
    expected_fields = {
        'config', 'strategy', 'loss', 'pos_weight', 'classes', 'normalization', 'amp_enabled',
        'device', 'trainable_parameters', 'total_parameters', 'train_images', 'val_images',
        'best_epoch', 'best_val_macro_auroc', 'best_metrics', 'best_thresholds', 'stopped_early',
        'history',
    }
    recorded = dict(active)
    if micro is not None:
        recorded['micro_batch_size'] = micro
    for report in (result, stored):
        assert isinstance(report, dict)
        assert set(report) == expected_fields | set(recorded)
        assert report['config'] == asdict(config)
        assert report['train_images'] == 11
        assert report['val_images'] == 7
        assert report['best_epoch'] == 1
        assert isinstance(report['history'], list) and len(report['history']) == 1
        assert report['history'][0]['val_loss'] == pytest.approx(_expected()[0], abs=1e-6, rel=1e-5)
        for key, value in recorded.items():
            assert type(report[key]) is int
            assert report[key] == value


@pytest.fixture
def guarded(monkeypatch, tmp_path):
    monkeypatch.setattr(train, 'CHECKPOINT_DIR', tmp_path / 'checkpoints')
    monkeypatch.setattr(train, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    guards = []
    for owner, name in (
        (train, 'load_split_frame'),
        (train, 'ChestXrayDataset'),
        (train, 'load_normalization'),
        (train, 'build_linear_probe'),
        (train.AutoModel, 'from_pretrained'),
        (train, 'DataLoader'),
    ):
        guard = Mock(side_effect=AssertionError(f'驗證完成前呼叫 {name}'))
        monkeypatch.setattr(owner, name, guard)
        guards.append(guard)
    yield
    for guard in guards:
        guard.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('entry', ['fit', 'train', 'val'])
@pytest.mark.parametrize('key', OPTIONS)
@pytest.mark.parametrize('bad', [True, False, 0, -1, 1.0, 2.5, '3'])
def test_c3_invalid_options_before_io(guarded, entry, key, bad):
    """驗收標準 3：兩入口在讀取資料、模型或建立產物前拒絕非正整數及布林選項。"""
    config = train.TrainConfig('invalid_options', workers=0, use_amp=False)
    options = {key: bad}
    with pytest.raises(ValueError):
        if entry == 'fit':
            train.fit(config, **options)
        else:
            train.make_loader(entry, config, MEAN, STD, **options)


@pytest.mark.parametrize('base', ['linear_probe', 'weighted_probe'])
@pytest.mark.parametrize('alias', ['exact', 'upper', 'space', 'dot', 'mixed'])
@pytest.mark.parametrize('key', OPTIONS)
def test_c3_protected_experiment_names(guarded, base, alias, key):
    """驗收標準 3：既有正式名稱及 Windows 大小寫、尾端空格與句點別名拒絕任一新選項。"""
    name = {
        'exact': base,
        'upper': base.upper(),
        'space': base + ' ',
        'dot': base + '.',
        'mixed': base.title() + ' . ',
    }[alias]
    config = train.TrainConfig(name, weighted=base == 'weighted_probe')
    with pytest.raises(ValueError):
        train.fit(config, **{key: 1})


@pytest.mark.parametrize('split', ['test', 'excluded', 'unknown'])
def test_c3_only_train_and_val(guarded, split):
    """驗收標準 3：新選項啟用時仍只允許 train 與 val，不讀取其他切分。"""
    config = train.TrainConfig('split_guard', workers=0, use_amp=False)
    with pytest.raises(ValueError):
        train.make_loader(split, config, MEAN, STD, val_batch_size=3, prefetch_factor=1)
