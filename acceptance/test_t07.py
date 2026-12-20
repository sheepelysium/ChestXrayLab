"""T07 比較實驗共用訓練流程，僅使用 CPU、合成資料與暫存目錄。"""

import json
import math
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, Dinov2Config, Dinov2Model

from chestxraylab import train
from chestxraylab.data import CLASSES, IMAGE_COL
from chestxraylab.evaluation import summarize, validation_thresholds
from chestxraylab.models import ChestXrayClassifier


DINO = 'facebook/dinov2-base'
RAD = 'microsoft/rad-dino'
WARNING = '預訓練看過全部 NIH 影像（含 val 與 test）'


def _backbone():
    config = Dinov2Config(
        image_size=28,
        patch_size=14,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        mlp_ratio=2,
    )
    model = Dinov2Model(config)
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            values = torch.arange(parameter.numel(), dtype=parameter.dtype)
            parameter.copy_(((values + index) % 17 - 8).reshape_as(parameter) / 100)
    return model


def _expected_names(model, strategy):
    names = set(dict(model.named_parameters()))
    head = {'head.weight', 'head.bias'}
    assert head <= names
    if strategy == 'linear_probe':
        return head
    if strategy == 'full':
        return names
    adapters = set()
    for projection in ('q_proj', 'v_proj'):
        prefix = f'backbone.encoder.layer.0.attention.{projection}.'
        for matrix in ('lora_A', 'lora_B'):
            matches = {
                key for key in names
                if key.startswith(prefix + matrix + '.') and key.endswith('.weight')
            }
            assert len(matches) == 1
            adapters.update(matches)
    return head | adapters


def _check_parameters(model, optimizer, config):
    expected = _expected_names(model, config.strategy)
    named = dict(model.named_parameters())
    assert {key for key, p in named.items() if p.requires_grad} == expected
    assert isinstance(optimizer, torch.optim.AdamW)
    actual = []
    by_id = {id(p): key for key, p in named.items()}
    for group in optimizer.param_groups:
        assert group['weight_decay'] == pytest.approx(config.weight_decay)
        for parameter in group['params']:
            key = by_id[id(parameter)]
            actual.append(key)
            rate = config.lr
            if config.strategy == 'full' and key.startswith('backbone.'):
                rate = config.backbone_lr
            assert group['lr'] == pytest.approx(rate)
    assert len(actual) == len(expected)
    assert set(actual) == expected
    if config.strategy == 'lora':
        attention = model.backbone.encoder.layer[0].attention
        for projection in (attention.q_proj, attention.v_proj):
            assert list(projection.r.values()) == [config.rank]
            assert list(projection.lora_alpha.values()) == [config.alpha]


@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize('weighted', [False, True])
def test_c1_prepare_experiment(strategy, weighted):
    """驗收標準 1：正類權重、可訓練參數、學習率及權重衰減符合設定。"""
    defaults = train.TrainConfig(name='linear_probe')
    assert defaults.strategy == 'linear_probe'
    assert defaults.weighted is False
    assert defaults.backbone_lr == 0.0001
    assert defaults.rank == 8 and defaults.alpha == 16
    config = train.TrainConfig(
        name='synthetic', strategy=strategy, weighted=weighted,
        lr=0.003, backbone_lr=0.0002, weight_decay=0.037, rank=2, alpha=6,
    )
    model = ChestXrayClassifier(_backbone(), num_classes=2)
    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=torch.float32)
    result = train.prepare_experiment(config, model, targets)
    assert isinstance(result, tuple) and len(result) == 2
    criterion, optimizer = result
    assert isinstance(criterion, nn.BCEWithLogitsLoss)
    if weighted:
        assert isinstance(criterion.pos_weight, torch.Tensor)
        assert criterion.pos_weight.device == targets.device
        torch.testing.assert_close(criterion.pos_weight, targets.new_tensor([3, 1 / 3]))
    else:
        assert criterion.pos_weight is None
    _check_parameters(model, optimizer, config)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'CHECKPOINT_DIR', tmp_path / 'weights')
    monkeypatch.setattr(train, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)

    def forbidden(*args, **kwargs):
        pytest.fail('不應讀取外部權重、正規化設定或正式資料')

    monkeypatch.setattr(AutoModel, 'from_pretrained', forbidden)
    monkeypatch.setattr(train, 'load_normalization', forbidden)
    monkeypatch.setattr(train, 'build_linear_probe', forbidden)
    monkeypatch.setattr(train, 'load_split_frame', forbidden)
    monkeypatch.setattr(train, 'make_loader', forbidden)
    return tmp_path


class _SyntheticDataset(TensorDataset):
    def __init__(self, labels, size):
        values = torch.arange(len(labels), dtype=torch.float32) / len(labels)
        images = values[:, None, None, None].expand(-1, 3, size, size).contiguous()
        super().__init__(images, labels)
        self._labels = labels
        self.frame = pd.DataFrame(labels.numpy(), columns=CLASSES)
        self.frame[IMAGE_COL] = [f'{i}.png' for i in range(len(labels))]


class _CountLoader(DataLoader):
    def __iter__(self):
        self.passes += 1
        return super().__iter__()


def _run(root, monkeypatch, strategy, weighted, backbone, scenario='first'):
    size = 28
    n = 200 if scenario == 'precision' else 4
    config = train.TrainConfig(
        name=f'fixture_{strategy}', backbone=backbone, strategy=strategy,
        weighted=weighted, input_size=size, batch_size=n, workers=0,
        max_epochs=2, patience=2, use_amp=False, limit=n,
        lr=0.002, backbone_lr=0.0003, rank=2, alpha=6, weight_decay=0.023,
    )
    train_y = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=torch.float32)
    train_y = train_y.repeat(n // 4, 7)
    val_y = torch.zeros(n, 14)
    val_y[n // 2:] = 1
    val_y[:, 1::2] = 1 - val_y[:, 1::2]
    raw = {
        'train': torch.cat([train_y, torch.ones(3, 14)]),
        'val': torch.cat([val_y, torch.zeros(3, 14)]),
    }
    frames = {}
    for split, labels in raw.items():
        frames[split] = pd.DataFrame(labels.numpy(), columns=CLASSES)
        frames[split][IMAGE_COL] = [f'{split}_{i}.png' for i in range(len(labels))]
    expected_weight = torch.tensor([3.0, 1 / 3] * 7)
    normal = ((0.11, 0.22, 0.33), (0.44, 0.55, 0.66))
    loaders = {}
    sources = []
    norms = []
    snapshots = []
    steps = []
    seeds = []
    original_step = train.train_step
    original_seed = train.seed_everything

    def seed(value):
        seeds.append(value)
        original_seed(value)

    def normalization(name):
        norms.append(name)
        return normal

    def pretrained(name, *args, **kwargs):
        sources.append(name)
        return _backbone()

    def probe(name):
        assert strategy == 'linear_probe'
        model = ChestXrayClassifier(pretrained(name))
        model.freeze_backbone()
        return model

    def frame(split):
        assert split in frames
        return frames[split].copy()

    def loader(split, config, mean, std):
        assert split in ('train', 'val')
        assert config.input_size == size and config.limit == n
        assert (tuple(mean), tuple(std)) == normal
        labels = raw[split][:config.limit].clone()
        dataset = _SyntheticDataset(labels, config.input_size)
        result = _CountLoader(dataset, batch_size=config.batch_size, shuffle=False)
        result.passes = 0
        loaders.setdefault(split, []).append(result)
        return result

    def step(model, images, targets, criterion, optimizer, scaler, *, use_amp):
        assert images.device.type == 'cpu'
        assert images.shape == (n, 3, size, size)
        assert targets.shape == (n, 14)
        assert isinstance(criterion, nn.BCEWithLogitsLoss)
        if weighted:
            torch.testing.assert_close(criterion.pos_weight, expected_weight)
        else:
            assert criterion.pos_weight is None
        if not steps:
            _check_parameters(model, optimizer, config)
        loss = original_step(
            model, images, targets, criterion, optimizer, scaler, use_amp=use_amp
        )
        steps.append(loss)
        return loss

    labels = val_y.numpy()
    good = np.where(labels == 1, 0.8, 0.2).astype(np.float32)
    good[:, 1::2] = np.where(labels[:, 1::2] == 1, 0.7, 0.3)
    if scenario == 'precision':
        first = good.copy()
        first[:n // 2, 0] = np.linspace(0.1, 0.4, n // 2)
        first[n // 2:, 0] = np.linspace(0.6, 0.9, n // 2)
        first[n // 2 - 1, 0], first[n // 2, 0] = (
            first[n // 2, 0], first[n // 2 - 1, 0]
        )
        scores = [first, good]
        best = 1
    elif scenario == 'tie':
        scores = [good, good * 0.5 + 0.1]
        best = 0
    else:
        first = good.copy()
        first[:, 0] = [0.9, 0.1, 0.8, 0.7]
        scores = [first, 1 - good]
        best = 0

    def evaluate(model, loader, criterion, device, *, use_amp):
        assert loader in loaders['val']
        assert device.type == 'cpu'
        index = len(snapshots)
        assert index < 2
        model.eval()
        images, targets = next(iter(loader))
        torch.testing.assert_close(targets, val_y)
        with torch.no_grad():
            assert model(images).shape == (n, 14)
        expected = _expected_names(model, strategy)
        assert {k for k, p in model.named_parameters() if p.requires_grad} == expected
        snapshots.append({
            k: p.detach().cpu().clone() for k, p in model.named_parameters() if k in expected
        })
        return 0.6 - index * 0.1, scores[index].copy(), targets.numpy().copy()

    monkeypatch.setattr(train, 'seed_everything', seed)
    monkeypatch.setattr(train, 'load_normalization', normalization)
    monkeypatch.setattr(AutoModel, 'from_pretrained', pretrained)
    monkeypatch.setattr(train, 'build_linear_probe', probe)
    monkeypatch.setattr(train, 'make_loader', loader)
    monkeypatch.setattr(train, 'load_split_frame', frame)
    monkeypatch.setattr(train, 'train_step', step)
    monkeypatch.setattr(train, 'evaluate', evaluate)
    result = train.fit(config)
    assert isinstance(result, dict)
    assert seeds and all(value == 42 for value in seeds)
    assert sources and all(name == backbone for name in sources)
    assert norms and all(name == backbone for name in norms)
    assert set(loaders) == {'train', 'val'}
    assert sum(item.passes for item in loaders['train']) == 2
    assert len(steps) == len(snapshots) == 2
    path = root / 'runs' / config.name / 'history.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    assert isinstance(record, dict)
    assert json.loads(json.dumps(result)) == record
    assert record['best_epoch'] == best + 1
    expected_score = summarize(labels, scores[best])['macro_auroc']
    assert record['best_val_macro_auroc'] == pytest.approx(expected_score, abs=1e-12)
    checkpoint = root / 'weights' / config.name
    saved = torch.load(checkpoint / 'best.pt', map_location='cpu', weights_only=True)
    assert isinstance(saved, dict) and saved['epoch'] == best + 1
    assert isinstance(saved['state'], dict)
    assert set(saved['state']) == set(snapshots[best])
    for key, value in snapshots[best].items():
        assert isinstance(saved['state'][key], torch.Tensor)
        torch.testing.assert_close(saved['state'][key], value, rtol=0, atol=0)
    probabilities = np.load(checkpoint / 'val_probs.npy', allow_pickle=False)
    assert isinstance(probabilities, np.ndarray)
    np.testing.assert_array_equal(probabilities, scores[best])
    return config, record, labels, scores, best, steps


@pytest.mark.parametrize('strategy', ['full', 'lora'])
@pytest.mark.parametrize('scenario', ['first', 'tie', 'precision'])
def test_c2_fit_train_only_and_best_checkpoint(isolated, monkeypatch, strategy, scenario):
    """驗收標準 2：只估計限定的 train 標籤，依未捨入分數保存首個最佳輪。"""
    _run(isolated, monkeypatch, strategy, True, DINO, scenario)


@pytest.mark.parametrize(
    ('strategy', 'weighted', 'backbone'),
    [
        ('linear_probe', False, DINO),
        ('linear_probe', True, DINO),
        ('full', True, RAD),
        ('lora', False, RAD),
    ],
)
def test_c3_history_and_best_validation_metrics(
    isolated, monkeypatch, strategy, weighted, backbone
):
    """驗收標準 3：正式紀錄保存模型、每輪資源與最佳輪 T04 指標及警語。"""
    config, record, labels, scores, best, steps = _run(
        isolated, monkeypatch, strategy, weighted, backbone
    )
    assert isinstance(record['config'], dict)
    assert record['config'] == asdict(config)
    assert record['strategy'] == strategy
    assert record['loss'] == ('weighted_bce' if weighted else 'bce')
    if weighted:
        assert isinstance(record['pos_weight'], list)
        assert record['pos_weight'] == pytest.approx([3.0, 1 / 3] * 7)
    else:
        assert record['pos_weight'] is None
    if backbone == RAD:
        assert isinstance(record['warning'], str)
        assert WARNING in record['warning']
    assert isinstance(record['history'], list) and len(record['history']) == 2
    for index, row in enumerate(record['history']):
        assert isinstance(row, dict) and row['epoch'] == index + 1
        for field in (
            'train_seconds', 'epoch_seconds', 'gpu_peak_gb', 'train_loss',
            'val_loss', 'val_macro_auroc',
        ):
            assert type(row[field]) in (int, float)
            assert math.isfinite(row[field]) and row[field] >= 0
        assert row['epoch_seconds'] >= row['train_seconds']
        assert row['gpu_peak_gb'] == 0
        assert row['train_loss'] == pytest.approx(steps[index])
        assert row['val_loss'] == pytest.approx(0.6 - index * 0.1)
        summary = summarize(labels, scores[index])
        assert row['val_macro_auroc'] == pytest.approx(summary['macro_auroc'], abs=1e-12)
    for field, expected in (
        ('best_metrics', summarize(labels, scores[best])),
        ('best_thresholds', validation_thresholds(labels, scores[best])),
    ):
        actual = record[field]
        assert isinstance(actual, dict) and actual.keys() == expected.keys()
        for key, value in expected.items():
            assert type(actual[key]) is type(value)
            if isinstance(value, list):
                assert all(type(item) is float for item in actual[key])
            assert actual[key] == pytest.approx(value, abs=1e-12)


@pytest.mark.parametrize(
    'changes',
    [
        {'strategy': 'unknown'},
        {'strategy': 'FULL'},
        {'strategy': 'full', 'backbone': 'other/dinov2-base'},
        {'strategy': 'lora', 'backbone': 'microsoft/BiomedCLIP'},
        {'strategy': 'linear_probe', 'backbone': 'facebook/dinov2-small'},
        {'strategy': 'full', 'seed': 43},
        {'strategy': 'full', 'backbone_lr': 0},
        {'strategy': 'full', 'backbone_lr': 0.001},
        {'strategy': 'full', 'backbone_lr': 0.002},
        {'strategy': 'full', 'lr': float('inf')},
        {'strategy': 'full', 'backbone_lr': float('nan')},
        {'strategy': 'lora', 'rank': 0},
        {'strategy': 'lora', 'rank': 1.5},
        {'strategy': 'lora', 'alpha': -1},
        {'strategy': 'lora', 'alpha': True},
    ],
)
def test_c4_reject_invalid_before_loading(isolated, changes):
    """驗收標準 4：無效策略、來源、種子及策略參數須在讀取前拒絕。"""
    config = train.TrainConfig(name='invalid_trial', **changes)
    with pytest.raises(ValueError):
        train.fit(config)


@pytest.mark.parametrize(
    'changes',
    [
        {'backbone': RAD},
        {'input_size': 448},
        {'batch_size': 32},
        {'lr': 0.002},
        {'weight_decay': 0.01},
        {'max_epochs': 2},
        {'patience': 1},
        {'workers': 0},
        {'use_amp': False},
        {'seed': 43},
        {'limit': 4},
        {'strategy': 'full'},
        {'strategy': 'lora'},
        {'weighted': True},
        {'backbone_lr': 0.0002},
        {'rank': 4},
        {'alpha': 8},
    ],
)
def test_c4_reserved_baseline_name(isolated, changes):
    """驗收標準 4：保留名稱 linear_probe 只能使用全部 M2 預設設定。"""
    defaults = train.TrainConfig(name='linear_probe')
    assert defaults.strategy == 'linear_probe'
    assert defaults.weighted is False
    config = train.TrainConfig(name='linear_probe', **changes)
    with pytest.raises(ValueError):
        train.fit(config)

@pytest.mark.parametrize('scenario', ['precision', 'tie'])
def test_c3_best_epoch_evidence(isolated, monkeypatch, scenario):
    """驗收標準 3：後輪勝出或同分時，兩組統計必須同時對應真正最佳輪。"""
    _, record, labels, scores, best, _ = _run(
        isolated, monkeypatch, 'full', True, DINO, scenario
    )
    for key, metric in [('best_metrics', summarize), ('best_thresholds', validation_thresholds)]:
        expected = metric(labels, scores[best])
        assert record[key].keys() == expected.keys()
        for field, value in expected.items():
            assert record[key][field] == pytest.approx(value, rel=0, abs=1e-12)

def test_c4_default_probe_guard(isolated, monkeypatch):
    """驗收標準 4：原設定可達模型建構，已有成果則不得觸碰。"""
    config = train.TrainConfig(name='linear_probe')
    assert config.strategy == 'linear_probe' and config.weighted is False
    class ReachedModel(Exception):
        pass
    def probe(name):
        assert name == DINO
        raise ReachedModel
    monkeypatch.setattr(train, 'load_normalization', lambda name: ((0.,)*3, (1.,)*3))
    monkeypatch.setattr(train, 'build_linear_probe', probe)
    monkeypatch.setattr(train, 'make_loader', lambda *a, **k: DataLoader(
        _SyntheticDataset(torch.tensor([[0., 1.], [1., 0.]]).repeat(1, 7), 28)))
    with pytest.raises(ReachedModel):
        train.fit(config)
    paths = [isolated / folder / config.name / file for folder, file in
             [('weights', 'best.pt'), ('weights', 'val_probs.npy'),
              ('runs', 'history.json'), ('runs', 'curves.png')]]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    with pytest.raises(FileExistsError):
        train.fit(config)
    assert all(path.read_bytes() == path.name.encode() for path in paths)

@pytest.mark.parametrize('strategy', ['linear_probe', 'full', 'lora'])
@pytest.mark.parametrize('changes', [{'backbone_lr': 0}, {'backbone_lr': 0.001},
                                     {'rank': 0}, {'alpha': 0}])
def test_c4_common_limits_before_io(isolated, strategy, changes):
    """驗收標準 4：三種策略都必須在讀資料前檢查共用參數。"""
    config = train.TrainConfig(name='invalid_common', strategy=strategy, **changes)
    with pytest.raises(ValueError):
        train.fit(config)

def test_c2_weighted_probe_defaults_protect_baseline(isolated, monkeypatch):
    """驗收標準 2、3、4：正式 M3 參數走合成流程，不覆寫任何 M2 成果。"""
    config = train.TrainConfig(name='weighted_probe', weighted=True)
    assert config.limit is None and config.strategy == 'linear_probe'
    paths = [isolated / folder / 'linear_probe' / file for folder, file in
             [('weights', 'best.pt'), ('weights', 'val_probs.npy'),
              ('runs', 'history.json'), ('runs', 'curves.png')]]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    labels = {'train': torch.tensor([[1., 0.], [0., 1.], [0., 1.], [0., 1.]]).repeat(1, 7),
              'val': torch.tensor([[0., 1.], [1., 0.]]).repeat(2, 7)}
    def probe(name):
        assert name == DINO
        model = ChestXrayClassifier(_backbone())
        model.freeze_backbone()
        return model
    def loader(split, config, mean, std):
        assert split in labels and config.limit is None and config.input_size == 224
        return DataLoader(_SyntheticDataset(labels[split], 224), batch_size=config.batch_size)
    calls = []
    actual_step = train.train_step
    def step(model, images, targets, criterion, *args, **kwargs):
        assert criterion.pos_weight.tolist() == pytest.approx([3., 1/3]*7)
        calls.append(True)
        return actual_step(model, images, targets, criterion, *args, **kwargs)
    monkeypatch.setattr(train, 'load_normalization', lambda name: ((0.,)*3, (1.,)*3))
    monkeypatch.setattr(train, 'build_linear_probe', probe)
    monkeypatch.setattr(train, 'make_loader', loader)
    monkeypatch.setattr(train, 'train_step', step)
    train.fit(config)
    record = json.loads((isolated / 'runs' / config.name / 'history.json').read_text(encoding='utf-8'))
    assert calls and len(calls) == len(record['history'])
    assert record['config'] == asdict(config)
    assert record['loss'] == 'weighted_bce'
    assert record['pos_weight'] == pytest.approx([3., 1/3]*7)
    checkpoint = isolated / 'weights' / config.name
    probs = np.load(checkpoint / 'val_probs.npy', allow_pickle=False)
    assert record['best_metrics'] == summarize(labels['val'].numpy(), probs)
    assert record['best_thresholds'] == validation_thresholds(labels['val'].numpy(), probs)
    assert torch.load(checkpoint / 'best.pt', map_location='cpu', weights_only=True)['epoch'] == record['best_epoch']
    assert all(path.read_bytes() == path.name.encode() for path in paths)
