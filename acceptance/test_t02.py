import _io
import _sqlite3
import sqlite3
import sqlite3.dbapi2
import builtins
import importlib
import io
import math
import os
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
import torch


def _guard_name(owner, name):
    # CPython 3.11 的 _io.__name__ 為 io，身分仍與 io 模組不同。
    module = '_io' if owner is _io else owner.__name__
    return f'{module}.{name}'


@pytest.fixture
def build_loss(monkeypatch):
    """分別監控正式模組首次載入與每次工廠呼叫，包括例外路徑。"""
    # 在任何可能間接引用 losses 的專案模組前先檢查固定檔案。
    source_path = Path(__file__).resolve().parents[1] / 'src' / 'chestxraylab' / 'losses.py'
    _c5_check_loss_source(source_path.read_text(encoding='utf-8-sig'))
    import huggingface_hub
    import safetensors
    import safetensors.torch
    import safetensors.numpy
    import numpy as np
    import pandas as pd
    from PIL import Image

    import chestxraylab
    from chestxraylab import data, dataset, models, split, train, train_step

    guards = [
        (builtins, 'open'),
        (io, 'open'),
        (_io, 'open'),
        (_io, 'FileIO'),
        (_io, 'open_code'),
        (io, 'open_code'),
        (io, 'FileIO'),
        (os, 'open'),
        (os, 'fdopen'),
        (os, 'read'),
        (sys.modules[os.name], 'open'),
        (sys.modules[os.name], 'read'),
        *[(mod, name) for mod in (sqlite3, sqlite3.dbapi2, _sqlite3) for name in ('connect', 'Connection')],
        (Path, 'open'),
        (Path, 'read_text'),
        (Path, 'read_bytes'),
        (pd, 'read_csv'),
        (pd, 'read_parquet'),
        (pd, 'read_pickle'),
        (np, 'load'),
        (np, 'fromfile'),
        (Image, 'open'),
        (data, 'load_metadata'),
        (data, 'load_official_lists'),
        (data, 'load_bboxes'),
        (data, 'load_drain_annotations'),
        (split, 'load_split'),
        (dataset, 'load_split_frame'),
        (dataset.ChestXrayDataset, '__init__'),
        (torch.utils.data.DataLoader, '__init__'),
        (torch, 'load'),
        (torch, 'from_file'),
        (torch._C, 'PyTorchFileReader'),
        (torch._C, 'import_ir_module'),
        (torch.serialization, '_open_file'),
        (torch.serialization, '_open_zipfile_reader'),
        (safetensors, 'safe_open'),
        (safetensors.torch, 'safe_open'),
        (safetensors.torch, 'load_file'),
        (safetensors.numpy, 'safe_open'),
        (safetensors.numpy, 'load_file'),
        (torch.UntypedStorage, 'from_file'),
        (torch.storage.TypedStorage, 'from_file'),
        (np, 'memmap'),
        (np, 'loadtxt'),
        (np, 'genfromtxt'),
        (pd, 'read_table'),
        (pd, 'read_json'),
        (pd, 'read_fwf'),
        (pd, 'read_excel'),
        (pd, 'read_feather'),
        (torch.serialization, 'load'),
        (torch.jit, 'load'),
        (torch.nn.Module, 'load_state_dict'),
        (models, 'build_linear_probe'),
        (models, 'load_normalization'),
        (models.ChestXrayClassifier, '__init__'),
        (models.AutoModel, 'from_pretrained'),
        (models.AutoImageProcessor, 'from_pretrained'),
        (torch.hub, 'load'),
        (torch.hub, 'load_state_dict_from_url'),
        (torch.hub, 'download_url_to_file'),
        (huggingface_hub, 'hf_hub_download'),
        (huggingface_hub, 'snapshot_download'),
        (urllib.request, 'urlopen'),
        (urllib.request, 'urlretrieve'),
        (socket, 'create_connection'),
        (socket, 'getaddrinfo'),
        (socket.socket, 'connect'),
        (socket.socket, 'connect_ex'),
        (subprocess, 'Popen'),
        (os, 'system'),
        (train, 'make_loader'),
        (train, 'fit'),
        (train_step, 'train_step'),
        (torch.Tensor, 'backward'),
        (torch.autograd, 'backward'),
        (torch.autograd, 'grad'),
    ]
    guards.extend(
        (cls, 'step')
        for cls in vars(torch.optim).values()
        if isinstance(cls, type) and issubclass(cls, torch.optim.Optimizer)
    )
    if hasattr(train, 'train_step'):
        guards.append((train, 'train_step'))

    originals = [(owner, name, getattr(owner, name)) for owner, name in guards]
    import_calls = []
    calls = []
    active_calls = import_calls

    def forbidden(name, dependency):
        def reject(*args, **kwargs):
            # 僅放行 CPython 載入模組程式碼的呼叫者，工廠直接呼叫仍會被擋。
            frame = sys._getframe(1)
            # CPython 的 open_code 會再經 _io.open，追溯至原始載入器。
            while frame.f_code is reject.__code__:
                frame = frame.f_back
            if (
                name in {'_io.open', '_io.open_code', 'io.open_code', '_io.FileIO'}
                and frame.f_globals.get('__name__') in {
                    'importlib._bootstrap_external', '_frozen_importlib_external'
                }
                and frame.f_code.co_name == 'get_data'
                and args and str(args[0]).endswith(('.py', '.pyc'))
            ):
                return dependency(*args, **kwargs)
            active_calls.append(name)
            pytest.fail(f'losses 呼叫了禁止的操作：{name}')

        return reject

    def install_guards(patch, losses=None):
        aliases = [] if losses is None else list(vars(losses).items())
        for owner, name, dependency in originals:
            blocker = forbidden(_guard_name(owner, name), dependency)
            patch.setattr(owner, name, blocker)
            for alias, value in aliases:
                if value is dependency or (
                    getattr(dependency, '__self__', None) is not None
                    and getattr(value, '__self__', None) is dependency.__self__
                    and getattr(dependency, '__func__', None) is not None
                    and getattr(value, '__func__', None) is dependency.__func__
                ):
                    patch.setattr(losses, alias, blocker)

    # 隔離既有快取，結束後還原其他測試原先持有的模組及套件屬性。
    module_name = 'chestxraylab.losses'
    missing = object()
    previous_module = sys.modules.pop(module_name, missing)
    previous_attribute = vars(chestxraylab).pop('losses', missing)
    try:
        # 保留 Python 的正常模組載入機制，不攔截 importlib 使用的 open_code。
        try:
            with monkeypatch.context() as patch:
                patch.setattr(sys, 'dont_write_bytecode', True)
                install_guards(patch)
                losses = importlib.import_module(module_name)
        finally:
            assert import_calls == []

        import inspect
        signature = inspect.signature(losses.build_loss)
        assert tuple(signature.parameters) == ('train_targets', 'weighted')
        assert signature.parameters['train_targets'].default is inspect.Parameter.empty
        assert signature.parameters['train_targets'].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert signature.parameters['weighted'].kind == inspect.Parameter.KEYWORD_ONLY
        assert signature.parameters['weighted'].default is inspect.Parameter.empty
        active_calls = calls

        def guarded_build_loss(train_targets, *, weighted):
            calls.clear()
            try:
                with monkeypatch.context() as patch:
                    install_guards(patch, losses)
                    return losses.build_loss(train_targets, weighted=weighted)
            finally:
                assert calls == []

        yield guarded_build_loss
    finally:
        sys.modules.pop(module_name, None)
        vars(chestxraylab).pop('losses', None)
        if previous_module is not missing:
            sys.modules[module_name] = previous_module
        if previous_attribute is not missing:
            vars(chestxraylab)['losses'] = previous_attribute


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32, torch.float64])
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
def test_c1_weighted_pos_weight(build_loss, dtype, values, expected_weights, device):
    """驗收標準 1：整數與浮點標籤均能建立同裝置的浮點正類權重向量，且輸入不變。"""
    targets = torch.tensor(values, dtype=dtype, device=device)
    original = targets.clone()

    criterion = build_loss(targets, weighted=True)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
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
def test_c2_mean_loss_and_backward(build_loss, weighted, expected_gradient):
    """驗收標準 2：兩種模式的零 logits 平均損失均為 ln(2)，且反向傳播的首列梯度正確。"""
    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=torch.float32)
    original = targets.clone()
    logits = torch.zeros((4, 2), dtype=torch.float32, requires_grad=True)

    criterion = build_loss(targets, weighted=weighted)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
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


def test_c2_unweighted_nonzero_logits(build_loss):
    """驗收標準 2：無權重模式直接使用正負非零 logits 計算標準平均 BCE。"""
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    original = targets.clone()
    logits = torch.tensor([[2.0, -2.0], [-2.0, 2.0]], dtype=torch.float32)

    criterion = build_loss(targets, weighted=False)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    assert criterion.pos_weight is None

    loss = criterion(logits, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log1p(math.exp(-2.0)))
    _assert_targets_unchanged(targets, original)


def test_c2_weighted_nonzero_logits(build_loss):
    """驗收標準 2：加權模式直接使用非零 logits，按正類權重計算平均 BCE。"""
    targets = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.float32)
    original = targets.clone()
    logits = torch.tensor([[2.0], [0.0], [0.0]], dtype=torch.float32)

    criterion = build_loss(targets, weighted=True)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None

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


def _assert_unweighted_zero_logits(criterion, targets):
    float_targets = targets.to(dtype=torch.float32)
    logits = torch.zeros_like(float_targets)
    loss = criterion(logits, float_targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log(2.0))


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
        pytest.param(torch.tensor([[0.0], [1.0], [0.5]]), id='non-binary-fraction-single-column'),
        pytest.param(torch.tensor([[0, 1], [1, 0], [-1, 1]]), id='non-binary-negative'),
        pytest.param(
            torch.tensor([[0], [1], [-1], [1]]),
            id='non-binary-negative-interior-sum',
        ),
        pytest.param(torch.tensor(1), id='scalar'),
        pytest.param(torch.tensor([[[0, 1], [1, 0]]]), id='three-dimensional'),
        # 沿第 0 軸每個位置都有正負樣本，避免常數欄檢查掩蓋維度錯誤。
        pytest.param(
            torch.tensor([[[0., 1.]], [[1., 0.]]]), id='three-dimensional-mixed-labels',
        ),
    ],
)
def test_c3_reject_invalid_targets(build_loss, weighted, targets):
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


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32, torch.float64])
@pytest.mark.parametrize('values', _CONSTANT_COLUMN_CASES)
def test_c3_weighted_reject_constant_column(build_loss, values, dtype):
    """驗收標準 3：加權模式遇到任一全陰或全陽欄均拋出 ValueError。"""
    targets = torch.tensor(values, dtype=dtype)
    original = targets.clone()
    with pytest.raises(ValueError):
        build_loss(targets, weighted=True)
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32, torch.float64])
@pytest.mark.parametrize('values', _CONSTANT_COLUMN_CASES)
def test_c3_unweighted_accept_constant_column(build_loss, values, dtype):
    """驗收標準 3：無權重模式遇到全陰或全陽欄仍可建立標準平均 BCE 損失。"""
    targets = torch.tensor(values, dtype=dtype)
    original = targets.clone()
    criterion = build_loss(targets, weighted=False)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.pos_weight is None
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    _assert_unweighted_zero_logits(criterion, targets)
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32])
def test_c1_rare_classes_without_clipping(build_loss, dtype):
    """驗收標準 1：罕見正類與罕見負類均保留未裁切的原始比例。"""
    targets = torch.tensor([[1, 0]] + [[0, 1]] * 9, dtype=dtype)
    original = targets.clone()
    criterion = build_loss(targets, weighted=True)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    weight = criterion.pos_weight
    assert isinstance(weight, torch.Tensor)
    assert weight.is_floating_point()
    assert weight.device == targets.device
    assert weight.device == torch.device('cpu')
    assert weight.shape == (2,)
    expected = torch.tensor([9.0, 1.0 / 9.0], dtype=weight.dtype, device=targets.device)
    torch.testing.assert_close(weight, expected)
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('weighted', [False, True])
def test_c2_fourteen_classes_nonzero_logits_and_gradients(build_loss, weighted):
    """驗收標準 2：十四欄非零 logits 的平均損失與完整梯度符合未裁切的類別比例。"""
    positive_counts = [1, 9, 2, 8, 3, 7, 4, 6, 5, 1, 8, 2, 9, 4]
    ratios = [9.0, 1 / 9, 4.0, 1 / 4, 7 / 3, 3 / 7, 1.5, 2 / 3,
              1.0, 9.0, 1 / 4, 4.0, 1 / 9, 1.5]
    values = [
        [int((row + col) % 10 < count) for col, count in enumerate(positive_counts)]
        for row in range(10)
    ]
    targets = torch.tensor(values, dtype=torch.float32)
    original = targets.clone()
    scores = [
        [(-1.0 if (row + col) % 2 else 1.0) * (1 + (row * 14 + col) % 7) / 4
         for col in range(14)]
        for row in range(10)
    ]
    logits = torch.tensor(scores, dtype=torch.float32, requires_grad=True)
    criterion = build_loss(targets, weighted=weighted)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (14,)
        torch.testing.assert_close(
            weight, torch.tensor(ratios, dtype=weight.dtype, device=targets.device)
        )
    else:
        assert criterion.pos_weight is None
    _assert_targets_unchanged(targets, original)

    terms = []
    gradients = []
    for labels, row_scores in zip(values, scores):
        row_gradients = []
        for col, (label, score) in enumerate(zip(labels, row_scores)):
            factor = ratios[col] if weighted and label else 1.0
            sign = -1.0 if label else 1.0
            terms.append(factor * math.log1p(math.exp(sign * score)))
            derivative = sign * factor / (1.0 + math.exp(-sign * score))
            row_gradients.append(derivative / 140)
        gradients.append(row_gradients)

    loss = criterion(logits, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.requires_grad
    assert loss.item() == pytest.approx(math.fsum(terms) / 140, rel=1e-6)
    loss.backward()
    assert isinstance(logits.grad, torch.Tensor)
    assert logits.grad.shape == (10, 14)
    torch.testing.assert_close(
        logits.grad, torch.tensor(gradients, dtype=logits.dtype), rtol=1e-5, atol=1e-8
    )
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('weighted', [False, True])
def test_c4_build_loss_uses_only_supplied_targets(build_loss, weighted):
    """驗收標準 4：兩模式只使用傳入標籤，禁止讀檔、載入資料或模型、下載權重及訓練。"""
    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]])
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (2,)
        expected = torch.tensor([5.0, 1.0 / 5.0], dtype=weight.dtype, device=targets.device)
        torch.testing.assert_close(weight, expected)
    else:
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, targets)
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32])
def test_c4_consecutive_weighted_single_class_calls(build_loss, dtype):
    """驗收標準 4：連續加權呼叫只依當次單欄標籤計算，且不覆寫先前權重。"""
    first_targets = torch.tensor([[1], [0], [0], [0]], dtype=dtype)
    second_targets = torch.tensor([[0], [1], [1], [1]], dtype=dtype)
    first_original = first_targets.clone()
    second_original = second_targets.clone()

    first = build_loss(first_targets, weighted=True)
    assert isinstance(first, torch.nn.BCEWithLogitsLoss)
    assert first.reduction == 'mean'
    assert first.weight is None
    first_weight = first.pos_weight
    assert isinstance(first_weight, torch.Tensor)
    assert first_weight.is_floating_point()
    assert first_weight.device == first_targets.device
    assert first_weight.shape == (1,)
    expected_first = first_weight.new_tensor([3.0])
    torch.testing.assert_close(first_weight, expected_first)
    _assert_targets_unchanged(first_targets, first_original)

    second = build_loss(second_targets, weighted=True)
    assert isinstance(second, torch.nn.BCEWithLogitsLoss)
    assert second.reduction == 'mean'
    assert second.weight is None
    second_weight = second.pos_weight
    assert isinstance(second_weight, torch.Tensor)
    assert second_weight.is_floating_point()
    assert second_weight.device == second_targets.device
    assert second_weight.shape == (1,)
    torch.testing.assert_close(second_weight, second_weight.new_tensor([1.0 / 3.0]))
    torch.testing.assert_close(first.pos_weight, expected_first)
    torch.testing.assert_close(first_weight, expected_first)
    _assert_targets_unchanged(first_targets, first_original)
    _assert_targets_unchanged(second_targets, second_original)


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32])
@pytest.mark.parametrize(
    'values',
    [
        pytest.param([[0]], id='single-negative'),
        pytest.param([[1]], id='single-positive'),
        pytest.param([[0, 1]], id='single-row-opposite-constants'),
        pytest.param([[0, 1], [0, 1]], id='all-columns-constant'),
        pytest.param([[0], [0], [0]], id='single-column-all-negative'),
        pytest.param([[1], [1], [1]], id='single-column-all-positive'),
    ],
)
@pytest.mark.parametrize('weighted', [False, True])
def test_c3_no_mixed_column_required_for_unweighted(build_loss, values, dtype, weighted):
    """驗收標準 3：所有欄皆為常數時，加權拒絕，無權重仍接受單列、單欄及多欄矩陣。"""
    targets = torch.tensor(values, dtype=dtype)
    original = targets.clone()

    if weighted:
        with pytest.raises(ValueError):
            build_loss(targets, weighted=True)
    else:
        criterion = build_loss(targets, weighted=False)
        assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
        assert criterion.reduction == 'mean'
        assert criterion.weight is None
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, targets)

    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('weighted_first', [False, True])
def test_c4_interleaved_modes_preserve_independent_results(build_loss, weighted_first):
    """驗收標準 4：交錯切換模式及標籤比例時，每次結果均獨立且保留未裁切權重。"""
    a = torch.tensor([[1, 0]] + [[0, 1]] * 7, dtype=torch.int64)
    b = torch.tensor([[0, 1]] + [[1, 0]] * 7, dtype=torch.float32)
    a_original = a.clone()
    b_original = b.clone()
    cases = [
        (a, True, [7.0, 1.0 / 7.0]),
        (b, False, None),
        (b, True, [1.0 / 7.0, 7.0]),
        (a, False, None),
    ]
    if not weighted_first:
        cases = cases[1:] + cases[:1]

    results = []
    for targets, weighted, ratios in cases:
        criterion = build_loss(targets, weighted=weighted)
        results.append((criterion, targets, ratios))
        for previous, supplied, expected in results:
            assert isinstance(previous, torch.nn.BCEWithLogitsLoss)
            assert previous.reduction == 'mean'
            assert previous.weight is None
            if expected is None:
                assert previous.pos_weight is None
                _assert_unweighted_zero_logits(previous, supplied)
            else:
                weight = previous.pos_weight
                assert isinstance(weight, torch.Tensor)
                assert weight.is_floating_point()
                assert weight.device == supplied.device
                assert weight.shape == (2,)
                torch.testing.assert_close(weight, weight.new_tensor(expected))
        _assert_targets_unchanged(a, a_original)
        _assert_targets_unchanged(b, b_original)


def test_c4_recompute_after_supplied_tensor_changes(build_loss):
    """驗收標準 4：同一張量內容由呼叫方變更後，重新計算當次權重並保留先前結果。"""
    targets = torch.tensor([[1], [0], [0], [0], [0], [0]], dtype=torch.float32)
    original = targets.clone()
    first = build_loss(targets, weighted=True)
    assert isinstance(first, torch.nn.BCEWithLogitsLoss)
    assert first.reduction == 'mean'
    assert first.weight is None
    first_weight = first.pos_weight
    assert isinstance(first_weight, torch.Tensor)
    assert first_weight.is_floating_point()
    assert first_weight.device == targets.device
    assert first_weight.shape == (1,)
    expected_first = first_weight.new_tensor([5.0])
    torch.testing.assert_close(first_weight, expected_first)
    _assert_targets_unchanged(targets, original)

    targets.copy_(torch.tensor([[0.0], [1.0], [1.0], [1.0], [1.0], [1.0]]))
    changed = targets.clone()
    second = build_loss(targets, weighted=True)
    assert isinstance(second, torch.nn.BCEWithLogitsLoss)
    assert second.reduction == 'mean'
    assert second.weight is None
    second_weight = second.pos_weight
    assert isinstance(second_weight, torch.Tensor)
    assert second_weight.is_floating_point()
    assert second_weight.device == targets.device
    assert second_weight.shape == (1,)
    torch.testing.assert_close(second_weight, second_weight.new_tensor([1.0 / 5.0]))
    torch.testing.assert_close(first.pos_weight, expected_first)
    torch.testing.assert_close(first_weight, expected_first)
    _assert_targets_unchanged(targets, changed)


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize(
    'invalid',
    [
        pytest.param(torch.empty((0, 1)), id='empty-single-column'),
        pytest.param(torch.empty((1, 0)), id='empty-single-row'),
        pytest.param(torch.empty((0, 0)), id='both-dimensions-empty'),
        pytest.param(torch.tensor([1]), id='one-dimensional-single-value'),
        pytest.param(torch.tensor([[2.0]]), id='single-non-binary-value'),
        pytest.param(torch.tensor([[float('nan')]]), id='single-nan'),
    ],
)
def test_c3_validate_each_call_after_valid_input(build_loss, weighted, invalid):
    """驗收標準 3：成功建立損失後仍逐次拒絕空矩陣、非二維、非二元及非有限標籤。"""
    valid = torch.tensor([[1.0], [0.0], [0.0]])
    valid_original = valid.clone()
    targets = invalid.clone()
    original = targets.clone()
    criterion = build_loss(valid, weighted=weighted)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == valid.device
        assert weight.shape == (1,)
        torch.testing.assert_close(weight, weight.new_tensor([2.0]))
    else:
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, valid)

    with pytest.raises(ValueError):
        build_loss(targets, weighted=weighted)
    _assert_targets_unchanged(targets, original)
    _assert_targets_unchanged(valid, valid_original)
    if weighted:
        torch.testing.assert_close(criterion.pos_weight, weight.new_tensor([2.0]))
    else:
        assert criterion.pos_weight is None


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.int32, torch.int16, torch.int8, torch.uint8])
@pytest.mark.parametrize(
    ('n_rows', 'positive_counts', 'expected_ratios'),
    [
        pytest.param(100, [1, 99], [99.0, 1.0 / 99.0], id='blind-100'),
        pytest.param(100, [99, 1], [1.0 / 99.0, 99.0], id='blind-100-reversed'),
        pytest.param(77706, [1], [77705.0], id='train-single-rare-positive'),
        pytest.param(77706, [77705], [1.0 / 77705.0], id='train-single-rare-negative'),
        pytest.param(
            77706, [1, 77705], [77705.0, 1.0 / 77705.0], id='train-extremes'
        ),
        pytest.param(
            77706, [77705, 1], [1.0 / 77705.0, 77705.0], id='train-extremes-reversed'
        ),
        pytest.param(
            77706,
            [2, 38853, 77704],
            [38852.0, 1.0, 1.0 / 38852.0],
            id='train-two-minority-examples',
        ),
        pytest.param(
            77706,
            [77703, 1, 3, 77705],
            [3.0 / 77703.0, 77705.0, 77703.0 / 3.0, 1.0 / 77705.0],
            id='train-interleaved-extremes',
        ),
    ],
)
def test_c1_unclipped_extreme_ratios_and_bce(build_loss, dtype, n_rows, positive_counts, expected_ratios):
    """驗收標準 1：百筆盲寫案例與完整訓練集規模的極端比例均按欄保留，並用於平均 BCE。"""
    columns = len(positive_counts)
    targets = torch.zeros((n_rows, columns), dtype=dtype)
    for col, count in enumerate(positive_counts):
        if col % 2:
            targets[-count:, col] = 1
        else:
            targets[:count, col] = 1
    original = targets.clone()
    criterion = build_loss(targets, weighted=True)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    weight = criterion.pos_weight
    assert isinstance(weight, torch.Tensor)
    assert weight.is_floating_point()
    assert weight.device == targets.device
    assert weight.shape == (columns,)
    assert torch.isfinite(weight).all().item()
    expected = torch.tensor(expected_ratios, dtype=torch.float64, device=targets.device)
    torch.testing.assert_close(weight.double(), expected, rtol=1e-6, atol=0.0)
    _assert_targets_unchanged(targets, original)

    # 使用獨立小批次，讓每欄都有正負樣本，且微小權重的梯度也能單獨驗證。
    labels = torch.tensor([[1.0] * columns, [0.0] * columns], dtype=torch.float64)
    scores = [
        [(-1.0 if col % 2 else 1.0) * (col + 1) / 2.0 for col in range(columns)],
        [(1.0 if col % 2 else -1.0) * (col + 2) / 3.0 for col in range(columns)],
    ]
    logits = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
    terms = []
    gradients = [[], []]
    for col, ratio in enumerate(expected_ratios):
        positive_score = scores[0][col]
        negative_score = scores[1][col]
        terms.append(ratio * math.log1p(math.exp(-positive_score)))
        terms.append(math.log1p(math.exp(negative_score)))
        gradients[0].append(-ratio / (1.0 + math.exp(positive_score)) / (2 * columns))
        gradients[1].append(1.0 / (1.0 + math.exp(-negative_score)) / (2 * columns))

    loss = criterion(logits, labels)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.requires_grad
    assert loss.item() == pytest.approx(math.fsum(terms) / (2 * columns), rel=1e-6, abs=0.0)
    loss.backward()
    assert isinstance(logits.grad, torch.Tensor)
    assert logits.grad.shape == (2, columns)
    torch.testing.assert_close(
        logits.grad, torch.tensor(gradients, dtype=torch.float64), rtol=1e-6, atol=0.0
    )
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32])
@pytest.mark.parametrize('rare_first', [True, False])
def test_c1_extreme_ratios_across_call_and_row_order(build_loss, dtype, rare_first):
    """驗收標準 1：跨呼叫、列序及欄序切換時，極端正類權重仍按當次標籤計算且不裁切。"""
    rare = torch.zeros((77706, 1), dtype=dtype)
    rare[-1, 0] = 1
    common = 1 - rare
    cases = [
        (rare, [77705.0]),
        (common, [1.0 / 77705.0]),
        (torch.cat((rare, common), dim=1), [77705.0, 1.0 / 77705.0]),
        (torch.cat((common, rare), dim=1).flip(0), [1.0 / 77705.0, 77705.0]),
    ]
    if not rare_first:
        cases.reverse()
    results = []
    for targets, ratios in cases:
        original = targets.clone()
        criterion = build_loss(targets, weighted=True)
        results.append((criterion, targets, original, ratios))
        for previous, supplied, snapshot, expected_ratios in results:
            assert isinstance(previous, torch.nn.BCEWithLogitsLoss)
            assert previous.reduction == 'mean'
            assert previous.weight is None
            weight = previous.pos_weight
            assert isinstance(weight, torch.Tensor)
            assert weight.is_floating_point()
            assert weight.device == supplied.device
            assert weight.shape == (len(expected_ratios),)
            expected = torch.tensor(expected_ratios, dtype=torch.float64, device=supplied.device)
            torch.testing.assert_close(weight.double(), expected, rtol=1e-6, atol=0.0)
            _assert_targets_unchanged(supplied, snapshot)

            labels = torch.ones((1, len(expected_ratios)), dtype=torch.float64)
            logits = torch.full_like(labels, -1.25)
            loss = previous(logits, labels)
            assert isinstance(loss, torch.Tensor)
            assert loss.is_floating_point()
            assert loss.shape == ()
            expected_loss = math.fsum(expected_ratios) * math.log1p(math.exp(1.25)) / len(expected_ratios)
            assert loss.item() == pytest.approx(expected_loss, rel=1e-6, abs=0.0)


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize(
    'values',
    [
        pytest.param([[0, 0], [1, 1], [0, 2], [1, 0]], id='last-column-two-interior-sum'),
        pytest.param([[0, 1], [1, 0], [0, float('nan')]], id='last-column-nan'),
        pytest.param(
            [[0, 1, 0], [1, 0, 1], [0, 0.5, 1], [1, 1, 0]],
            id='middle-column-fraction',
        ),
    ],
)
def test_c3_reject_invalid_middle_and_last_column_examples(build_loss, weighted, values):
    """驗收標準 3：兩模式均拒絕末欄的 2、NaN 及中間欄的 0.5，並保留原始標籤。"""
    targets = torch.tensor(values)
    original = targets.clone()
    with pytest.raises(ValueError):
        build_loss(targets, weighted=weighted)
    _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize(
    ('invalid', 'dtype'),
    [
        pytest.param(-1, torch.int64, id='integer-negative'),
        pytest.param(2, torch.int64, id='integer-two'),
        pytest.param(-1.0, torch.float32, id='float-negative'),
        pytest.param(2.0, torch.float32, id='float-two'),
        pytest.param(0.5, torch.float32, id='fraction'),
        pytest.param(float('nan'), torch.float32, id='nan'),
        pytest.param(float('inf'), torch.float32, id='positive-infinity'),
        pytest.param(float('-inf'), torch.float32, id='negative-infinity'),
        pytest.param(-2.0**-23, torch.float32, id='just-below-zero'),
        pytest.param(2.0**-23, torch.float32, id='just-above-zero'),
        pytest.param(1.0 - 2.0**-24, torch.float32, id='just-below-one'),
        pytest.param(1.0 + 2.0**-23, torch.float32, id='just-above-one'),
        pytest.param(math.nextafter(1.0, 0.0), torch.float64, id='float64-below-one'),
        pytest.param(math.nextafter(1.0, 2.0), torch.float64, id='float64-above-one'),
    ],
)
@pytest.mark.parametrize('column', range(14), ids=lambda col: f'column-{col}')
def test_c3_reject_invalid_label_at_every_position(build_loss, weighted, invalid, dtype, column):
    """驗收標準 3：兩模式逐一拒絕十四欄各列的非二元、邊界偏差及非有限值，且輸入不變。"""
    # 每欄原有三個正類與三個負類，單一 2 或 -1 不會讓欄總和落在 0 或列數。
    baseline = torch.tensor(
        [[(row + col) % 2 for col in range(14)] for row in range(6)],
        dtype=dtype,
    )
    before = baseline.clone()
    valid = build_loss(baseline, weighted=weighted)
    _assert_targets_unchanged(baseline, before)
    assert isinstance(valid, torch.nn.BCEWithLogitsLoss)
    assert valid.reduction == 'mean'
    assert valid.weight is None
    if weighted:
        assert valid.pos_weight.shape == (14,)
        assert valid.pos_weight.is_floating_point()
        assert valid.pos_weight.device == baseline.device
        torch.testing.assert_close(valid.pos_weight, torch.ones_like(valid.pos_weight))
    else:
        assert valid.pos_weight is None
    for row in range(baseline.shape[0]):
        targets = baseline.clone()
        targets[row, column] = invalid
        original = targets.clone()
        with pytest.raises(ValueError):
            build_loss(targets, weighted=weighted)
        _assert_targets_unchanged(targets, original)


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('invalid', [False, True], ids=['return', 'raise-value-error'])
def test_c4_low_level_and_training_guards(build_loss, monkeypatch, weighted, invalid):
    """驗收標準 4：兩模式在正常及例外路徑均阻擋並記錄底層讀檔、梯度計算與參數更新。"""
    import _io

    targets = torch.tensor([[1.0, 0.0]] + [[0.0, 1.0]] * 4)
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (2,)
        torch.testing.assert_close(weight, weight.new_tensor([4.0, 0.25]))
    else:
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, targets)
    _assert_targets_unchanged(targets, original)

    losses = sys.modules['chestxraylab.losses']
    supplied = torch.tensor([[2.0]]) if invalid else targets
    if invalid:
        with pytest.raises(ValueError):
            build_loss(supplied, weighted=weighted)

    import huggingface_hub
    import safetensors
    import safetensors.torch
    import safetensors.numpy
    import numpy as np
    import pandas as pd
    from PIL import Image

    import chestxraylab
    from chestxraylab import data, dataset, models, split, train, train_step

    entries = [
        (builtins, 'open'),
        (io, 'open'),
        (_io, 'open'),
        (_io, 'FileIO'),
        (_io, 'open_code'),
        (io, 'open_code'),
        (io, 'FileIO'),
        (os, 'open'),
        (os, 'fdopen'),
        (os, 'read'),
        (sys.modules[os.name], 'open'),
        (sys.modules[os.name], 'read'),
        *[(mod, name) for mod in (sqlite3, sqlite3.dbapi2, _sqlite3) for name in ('connect', 'Connection')],
        (Path, 'open'),
        (Path, 'read_text'),
        (Path, 'read_bytes'),
        (pd, 'read_csv'),
        (pd, 'read_parquet'),
        (pd, 'read_pickle'),
        (np, 'load'),
        (np, 'fromfile'),
        (Image, 'open'),
        (data, 'load_metadata'),
        (data, 'load_official_lists'),
        (data, 'load_bboxes'),
        (data, 'load_drain_annotations'),
        (split, 'load_split'),
        (dataset, 'load_split_frame'),
        (dataset.ChestXrayDataset, '__init__'),
        (torch.utils.data.DataLoader, '__init__'),
        (torch, 'load'),
        (torch, 'from_file'),
        (torch._C, 'PyTorchFileReader'),
        (torch._C, 'import_ir_module'),
        (torch.serialization, '_open_file'),
        (torch.serialization, '_open_zipfile_reader'),
        (safetensors, 'safe_open'),
        (safetensors.torch, 'safe_open'),
        (safetensors.torch, 'load_file'),
        (safetensors.numpy, 'safe_open'),
        (safetensors.numpy, 'load_file'),
        (torch.UntypedStorage, 'from_file'),
        (torch.storage.TypedStorage, 'from_file'),
        (np, 'memmap'),
        (np, 'loadtxt'),
        (np, 'genfromtxt'),
        (pd, 'read_table'),
        (pd, 'read_json'),
        (pd, 'read_fwf'),
        (pd, 'read_excel'),
        (pd, 'read_feather'),
        (torch.serialization, 'load'),
        (torch.jit, 'load'),
        (torch.nn.Module, 'load_state_dict'),
        (models, 'build_linear_probe'),
        (models, 'load_normalization'),
        (models.ChestXrayClassifier, '__init__'),
        (models.AutoModel, 'from_pretrained'),
        (models.AutoImageProcessor, 'from_pretrained'),
        (torch.hub, 'load'),
        (torch.hub, 'load_state_dict_from_url'),
        (torch.hub, 'download_url_to_file'),
        (huggingface_hub, 'hf_hub_download'),
        (huggingface_hub, 'snapshot_download'),
        (urllib.request, 'urlopen'),
        (urllib.request, 'urlretrieve'),
        (socket, 'create_connection'),
        (socket, 'getaddrinfo'),
        (socket.socket, 'connect'),
        (socket.socket, 'connect_ex'),
        (subprocess, 'Popen'),
        (os, 'system'),
        (train, 'make_loader'),
        (train, 'fit'),
        (train_step, 'train_step'),
        (torch.Tensor, 'backward'),
        (torch.autograd, 'backward'),
        (torch.autograd, 'grad'),
    ]
    if hasattr(train, 'train_step'):
        entries.append((train, 'train_step'))
    comprehensive = entries
    entries = [(_io, 'open_code'), (io, 'open_code'), (_io, 'open'), (_io, 'FileIO'), (torch.autograd, 'grad')]
    entries.extend([
        (torch._C, 'PyTorchFileReader'),
        (torch._C, 'import_ir_module'),
        (torch.serialization, '_open_file'),
        (torch.serialization, '_open_zipfile_reader'),
        (os, 'open'), (os, 'fdopen'), (os, 'read'),
        (sys.modules[os.name], 'open'), (sys.modules[os.name], 'read'),
        *[(mod, name) for mod in (sqlite3, sqlite3.dbapi2, _sqlite3) for name in ('connect', 'Connection')],
    ])
    entries.extend(
        (cls, 'step') for cls in vars(torch.optim).values()
        if isinstance(cls, type) and cls is not torch.optim.Optimizer
        and issubclass(cls, torch.optim.Optimizer)
    )

    entries = list(dict.fromkeys([*comprehensive, *entries]))
    for owner, name in entries:
        entry = f"{'_io' if owner is _io else owner.__name__}.{name}"
        escaped = []
        blocked = []

        def harmless(*args, **kwargs):
            escaped.append(entry)

        def probe(train_targets, *, weighted):
            try:
                getattr(owner, name)(object())
            except pytest.fail.Exception as exc:
                blocked.append(str(exc))
            if invalid:
                raise ValueError('合成標籤無效')
            return criterion

        with monkeypatch.context() as patch:
            # 先放無副作用的替身，即使 fixture 漏攔也不會讀檔或更新參數。
            patch.setattr(owner, name, harmless)
            patch.setattr(losses, 'build_loss', probe)
            with pytest.raises(AssertionError) as caught:
                build_loss(supplied, weighted=weighted)

        assert escaped == [], entry
        assert len(blocked) == 1, entry
        assert entry in blocked[0]
        assert entry in str(caught.value)
        if invalid:
            assert isinstance(caught.value.__context__, ValueError)
        else:
            assert caught.value.__context__ is None


@pytest.mark.parametrize('weighted', [False, True])
def test_c4_native_open_recorded_after_factory_catches_guard(build_loss, monkeypatch, weighted):
    """驗收標準 4：兩模式即使工廠捕捉平台原生 open 的監控例外並正常回傳，仍須阻擋且記錄呼叫。"""
    import os

    targets = torch.tensor([[1.0, 0.0]] + [[0.0, 1.0]] * 5)
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (2,)
        torch.testing.assert_close(weight, weight.new_tensor([5.0, 0.2]))
    else:
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, targets)
    _assert_targets_unchanged(targets, original)

    native = sys.modules[os.name]
    entry = f'{native.__name__}.open'
    losses = sys.modules['chestxraylab.losses']
    escaped = []
    blocked = []
    returned = []

    def harmless(*args, **kwargs):
        escaped.append(entry)

    def probe(train_targets, *, weighted):
        try:
            sys.modules[os.name].open('synthetic-targets.bin', os.O_RDONLY)
        except pytest.fail.Exception as exc:
            blocked.append(str(exc))
        returned.append(weighted)
        return criterion

    with monkeypatch.context() as patch:
        patch.setattr(native, 'open', harmless)
        patch.setattr(losses, 'build_loss', probe)
        with pytest.raises(AssertionError) as caught:
            build_loss(targets, weighted=weighted)

    assert escaped == []
    assert returned == [weighted]
    assert len(blocked) == 1
    assert entry in blocked[0]
    assert entry in str(caught.value)
    assert caught.value.__context__ is None


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize(
    'dtype',
    [
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ],
)
def test_c1_fourteen_asymmetric_ratios_across_label_dtypes(build_loss, weighted, dtype):
    """驗收標準 1：九種標籤型別在兩模式下均保留十四欄非對稱比例、正確梯度及原始輸入。"""
    counts = [1, 13, 4, 11, 2, 9, 6, 14, 3, 8, 12, 5, 10, 7]
    ratios = [14, 2 / 13, 11 / 4, 4 / 11, 13 / 2, 2 / 3, 3 / 2,
              1 / 14, 4, 7 / 8, 1 / 4, 2, 1 / 2, 8 / 7]
    targets = torch.tensor(
        [[int((row + 3 * col) % 15 < count) for col, count in enumerate(counts)]
         for row in range(15)],
        dtype=dtype,
    )
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)
    _assert_targets_unchanged(targets, original)

    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    factors = torch.tensor(ratios if weighted else [1.0] * 14, dtype=torch.float64)
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (14,)
        torch.testing.assert_close(weight.double(), factors, rtol=1e-6, atol=0.0)
    else:
        assert criterion.pos_weight is None

    # 獨立小批次讓每欄都有正負樣本，直接用解析式驗證平均損失與梯度。
    labels = torch.tensor([[1.0] * 14, [0.0] * 14], dtype=torch.float64)
    labels_original = labels.clone()
    logits = torch.tensor(
        [[math.log(2.0)] * 14, [-math.log(3.0)] * 14],
        dtype=torch.float64, requires_grad=True,
    )
    expected_loss = (factors.sum().item() * math.log(1.5) + 14 * math.log(4 / 3)) / 28
    expected_grad = torch.stack((-factors / 3, torch.full_like(factors, 0.25))) / 28

    loss = criterion(logits, labels)
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.requires_grad
    assert loss.item() == pytest.approx(expected_loss, rel=1e-6, abs=0.0)
    loss.backward()
    assert isinstance(logits.grad, torch.Tensor)
    torch.testing.assert_close(logits.grad, expected_grad, rtol=1e-6, atol=0.0)
    _assert_targets_unchanged(labels, labels_original)
    _assert_targets_unchanged(targets, original)


def _c5_check_loss_source(source):
    """僅解析原始碼，逐一核對模組依賴、名稱來源、屬性及呼叫。"""
    import ast

    tree = ast.parse(source)
    tensor_ops = set(
        'isin logical_xor sum mean count_nonzero numel isfinite isnan isinf is_floating_point '
        'amax amin min max allclose isclose square pow reciprocal nonzero '
        'all any eq ne gt ge lt le logical_and logical_or logical_not '
        'add sub subtract rsub mul multiply div divide true_divide neg negative abs absolute '
        'greater greater_equal less less_equal not_equal eq clone detach squeeze unsqueeze '
        'reshape zeros_like ones_like full_like where equal'.split()
    )
    methods = tensor_ops | set(
        'dim size item to float double long int bool type_as contiguous view'.split()
    )
    properties = {'shape', 'ndim', 'dtype', 'device'}
    dtypes = set(
        'float float16 float32 float64 double half bfloat16 bool uint8 '
        'int8 int16 int32 int64 int long'.split()
    )
    torch_calls = {'torch.' + name for name in tensor_ops | {'is_tensor', 'tensor', 'as_tensor'}}
    bce = 'torch.nn.BCEWithLogitsLoss'
    torch_calls.add(bce)
    torch_values = {'torch.' + name for name in dtypes | {'Tensor', 'dtype', 'device'}}
    modules = {'torch', 'torch.nn'}
    builtins_allowed = {'isinstance', 'len', 'bool', 'int', 'float', 'ValueError'}
    aliases = {}
    functions = set()
    constants = set()

    def require(condition, node):
        if not condition:
            raise AssertionError(
                f'losses.py 第 {getattr(node, "lineno", 0)} 行不在正面清單：{ast.unparse(node)}'
            )

    def bind(name, node):
        require(not name.startswith('__') and name not in builtins_allowed, node)
        require(name not in aliases and name not in functions and name not in constants, node)

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if isinstance(stmt, ast.ImportFrom):
                require(stmt.level == 0, stmt)
                if stmt.module == '__future__':
                    require(all(a.name == 'annotations' and a.asname is None for a in stmt.names), stmt)
                    continue
                require(stmt.module in modules, stmt)
            for alias in stmt.names:
                if isinstance(stmt, ast.Import):
                    require(alias.name in modules, stmt)
                    name = alias.asname or 'torch'
                    path = alias.name if alias.asname else 'torch'
                else:
                    name = alias.asname or alias.name
                    path = f'{stmt.module}.{alias.name}'
                    require(path in modules | torch_calls | torch_values, stmt)
                if name in aliases:
                    require(aliases[name] == path, stmt)
                else:
                    bind(name, stmt)
                    aliases[name] = path
        elif isinstance(stmt, ast.FunctionDef):
            bind(stmt.name, stmt)
            require(not stmt.decorator_list and not getattr(stmt, 'type_params', ()), stmt)
            functions.add(stmt.name)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            require(isinstance(stmt.value, ast.Constant), stmt)
            for target in targets:
                require(isinstance(target, ast.Name), target)
                bind(target.id, target)
                constants.add(target.id)
        else:
            require(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str), stmt)

    def imported_path(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.Attribute):
            base = imported_path(node.value)
            if base is not None:
                return f'{base}.{node.attr}'
        return None

    # BCE 建構結果是 Module，不能只靠方法名稱把它當作 Tensor。
    # 在各函式內追蹤別名，跨函式則跟隨實參及回傳值。分支合併保留所有可能來源。
    definitions = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
    module_names = {name: set() for name in definitions}
    returns_module = set()

    def module_result(node, scope):
        if isinstance(node, ast.Name):
            return node.id in module_names[scope] or imported_path(node) == bce
        if isinstance(node, ast.Attribute):
            return imported_path(node) == bce
        if isinstance(node, ast.Call):
            return imported_path(node.func) == bce or (
                isinstance(node.func, ast.Name) and node.func.id in returns_module
            )
        if isinstance(node, ast.IfExp):
            return module_result(node.body, scope) or module_result(node.orelse, scope)
        if isinstance(node, ast.Subscript):
            return module_result(node.value, scope)
        if isinstance(node, (ast.Tuple, ast.List)):
            return any(module_result(item, scope) for item in node.elts)
        if isinstance(node, ast.BoolOp):
            return any(module_result(item, scope) for item in node.values)
        return False

    def source_count():
        return len(returns_module) + sum(len(names) for names in module_names.values())

    previous = -1
    while previous != source_count():
        previous = source_count()
        for scope, fn in definitions.items():
            for node in ast.walk(fn):
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and module_result(node.value, scope):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    module_names[scope].update(t.id for t in targets if isinstance(t, ast.Name))
                elif isinstance(node, ast.Return) and module_result(node.value, scope):
                    returns_module.add(scope)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    name = node.func.id
                    if name in definitions:
                        params = definitions[name].args
                        for arg, param in zip(node.args, params.posonlyargs + params.args):
                            if module_result(arg, scope):
                                module_names[name].add(param.arg)
                        for kw in node.keywords:
                            if kw.arg and module_result(kw.value, scope):
                                module_names[name].add(kw.arg)

    for scope, fn in definitions.items():
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                require(not module_result(node.func.value, scope), node)

    def check(node, local):
        if node is None:
            return
        path = imported_path(node)
        if path is not None:
            require(path in torch_values or path == bce, node)
            return
        if isinstance(node, ast.Name):
            require(node.id in local | constants | {'bool', 'int', 'float', 'ValueError'}, node)
        elif isinstance(node, ast.Constant):
            require(type(node.value) in {str, int, float, bool, type(None)}, node)
        elif isinstance(node, ast.Attribute):
            require(node.attr in properties, node)
            check(node.value, local)
        elif isinstance(node, ast.Call):
            callee = node.func
            path = imported_path(callee)
            if path is not None:
                require(path in torch_calls, callee)
            elif isinstance(callee, ast.Name):
                require(callee.id in builtins_allowed | functions, callee)
            else:
                require(isinstance(callee, ast.Attribute) and callee.attr in methods, callee)
                check(callee.value, local)
            for arg in node.args:
                check(arg, local)
            for kw in node.keywords:
                require(kw.arg is not None and not kw.arg.startswith('_') and kw.arg != 'out', kw)
                check(kw.value, local)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                require(isinstance(target, ast.Name) and target.id in local | constants, target)
            if isinstance(node, ast.AnnAssign):
                check(node.annotation, local)
            check(node.value, local)
        elif isinstance(node, ast.Raise):
            require(node.cause is None and node.exc is not None, node)
            exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            # 流程空殼只會直接拋出此例外，仍須執行正式介面並在鎖定前逐項失敗。
            if isinstance(node.exc, ast.Name) and node.exc.id == 'NotImplementedError':
                stub = ast.parse(
                    'def build_loss(train_targets, *, weighted):\n    raise NotImplementedError\n'
                )
                require(ast.dump(tree) == ast.dump(stub), node)
                return
            require(isinstance(exc, ast.Name) and exc.id == 'ValueError', node)
            check(node.exc, local)
        elif isinstance(node, ast.Expr):
            require(isinstance(node.value, ast.Constant) and isinstance(node.value.value, str), node)
        elif isinstance(node, (ast.Return, ast.If, ast.IfExp, ast.Compare, ast.BoolOp,
                               ast.UnaryOp, ast.BinOp, ast.Subscript, ast.Slice,
                               ast.Tuple, ast.List, ast.JoinedStr, ast.FormattedValue)):
            for child in ast.iter_child_nodes(node):
                check(child, local)
        else:
            require(isinstance(node, (
                ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
                ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert, ast.Not,
                ast.UAdd, ast.USub, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt,
                ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
            )), node)

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        if not isinstance(stmt, ast.FunctionDef):
            check(stmt, set())
            continue
        args = stmt.args
        require(args.vararg is None and args.kwarg is None, stmt)
        params = args.posonlyargs + args.args + args.kwonlyargs
        local = {arg.arg for arg in params}
        local.update(n.id for n in ast.walk(stmt)
                     if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        for name in local:
            bind(name, stmt)
        for arg in params:
            check(arg.annotation, set())
        check(stmt.returns, set())
        for default in args.defaults + args.kw_defaults:
            if default is not None:
                require(isinstance(default, ast.Constant), default)
                check(default, set())
        for line in stmt.body:
            check(line, local)


@pytest.mark.parametrize('weighted', [False, True])
def test_c5_pure_tensor_loss_module(build_loss, weighted):
    """驗收標準 5：全模組僅允許純張量操作，兩模式均依傳入標籤建立正確的平均 BCE。"""
    from textwrap import dedent

    good = dedent('''
        from __future__ import annotations
        import torch as t
        from torch import Tensor, nn
        from torch.nn import BCEWithLogitsLoss as BCE

        def example(x: Tensor, *, weighted: bool) -> nn.BCEWithLogitsLoss:
            if x.ndim != 2 or x.numel() == 0:
                raise ValueError('shape')
            if not t.isfinite(x).all() or not ((x == 0) | (x == 1)).all():
                raise ValueError('labels')
            counts = x.sum(dim=0, dtype=t.float64)
            ratio = (x.shape[0] - counts) / counts
            return BCE(pos_weight=ratio if weighted else None, reduction='mean')
    ''')
    _c5_check_loss_source(good)
    stub = 'def build_loss(train_targets, *, weighted):\n    raise NotImplementedError\n'
    _c5_check_loss_source(stub)
    _c5_check_loss_source(dedent('''
        import torch
        import torch.nn as nn
        from torch import sum as total

        def example(x: torch.Tensor):
            if not isinstance(x, torch.Tensor):
                raise ValueError('tensor')
            n = total(x.to(dtype=torch.float32), dim=0)
            return nn.BCEWithLogitsLoss(pos_weight=torch.div(x.size(0) - n, n))
    '''))

    _c5_check_loss_source(dedent('''
        import torch
        from torch import divide as ratio
        def example(x):
            s = torch.multiply(x.sum(dim=0), 1.0)
            d = torch.subtract(x.size(0), s)
            return torch.divide(d, s) + ratio(d, s)
    '''))

    # 所有反例僅送入 AST，不匯入、不編譯執行，也不觸碰反例中的路徑。
    _c5_check_loss_source(dedent('''
        from torch.nn import BCEWithLogitsLoss as BCE
        def example(x):
            y = x.float()
            loss = BCE(pos_weight=y.to(dtype=x.dtype))
            alias = loss
            return alias
    '''))
    bad_modules = [
        'import torch\ndef helper():\n    return torch.nn.BCEWithLogitsLoss().float()',
        'import torch as t\ndef helper():\n    loss = t.nn.BCEWithLogitsLoss()\n'
        '    return loss.to(dtype=t.float32)',
        'from torch.nn import BCEWithLogitsLoss as BCE\ndef helper():\n'
        '    obj = BCE()\n    alias = obj\n    return alias.double()',
        'from torch.nn import BCEWithLogitsLoss as BCE\ndef helper(x):\n'
        '    obj = BCE() if x is None else x\n    return obj.float()',
        'from torch.nn import BCEWithLogitsLoss as BCE\ndef make():\n    return BCE()\n'
        'def helper():\n    return make().float()',
        'from torch.nn import BCEWithLogitsLoss as BCE\ndef cast(x):\n    return x.float()\n'
        'def helper():\n    return cast(BCE())',
        'from torch.nn import BCEWithLogitsLoss as BCE\ndef cast(x):\n    return x.float()\n'
        'def helper():\n    return cast(x=BCE())',
        'from torch.nn import BCEWithLogitsLoss as BCE\ndef helper():\n'
        '    return [BCE()][0].float()',
        good + '\ndef helper():\n    raise NotImplementedError\n',
        stub + '\ndef helper(x):\n    return x\n',
        stub.replace('build_loss', 'helper'),
        'import torch\n' + stub,
        'import torch\ndef build_loss(train_targets, *, weighted):\n'
        '    if False:\n        raise NotImplementedError\n'
        '    return torch.nn.BCEWithLogitsLoss()\n',
        'import os',
        'import pathlib as torch',
        'import torch.serialization as serial',
        'from torch import load as sum',
        'from torch.nn import Module as BCE',
        'from torch import *',
        'from .torch import Tensor',
        'from __future__ import division',
        'import torch\nreader = torch._C.PyTorchFileReader',
        'import torch\ntorch.load("local.pt")',
        'import torch\n@torch.no_grad()\ndef hidden(x):\n    return x',
        'import torch\ndef hidden(x=torch.load("local.pt")):\n    return x',
        'import torch\ndef hidden(x: torch.load("local.pt")):\n    return x',
        'import torch\ndef hidden(x):\n    return torch.load("local.pt")',
        'import torch as t\ndef hidden(t):\n    return t.sum()',
        'import torch as t\ndef hidden(x):\n    t = x\n    return t.sum()',
        'import torch\ntorch.sum = torch.load',
    ]
    bad_expressions = [
        'open("local.pt", "rb")',
        '__import__("os")',
        'getattr(t, "load")("local.pt")',
        'getattr(x, "sum")()',
        'vars(t)["load"]("local.pt")',
        'globals()["open"]("local.pt")',
        't.__dict__["load"]("local.pt")',
        'x.__class__.__mro__',
        't._C.PyTorchFileReader("local.pt")',
        't._C.import_ir_module(None, "local.pt")',
        't.serialization._open_file("local.pt", "rb")',
        't.serialization._open_zipfile_reader("local.pt")',
        't.from_file("local.pt")',
        't.UntypedStorage.from_file("local.pt")',
        't.jit.load("local.pt")',
        't.hub.download_url_to_file("url", "local.pt")',
        't.utils.data.DataLoader(x)',
        't.optim.SGD([x], lr=0.1)',
        't.autograd.grad(x, x)',
        'x.backward()',
        'x.numpy()',
        'x.storage()',
        'x.add_(1)',
        't.nn.functional.sigmoid(x)',
        't.unknown.sum(x)',
        't.nn.sum(x)',
        't.sum(x, dim=open("local.pt"))',
        't.sum(x, out=x)',
        't.sum(**options)',
        '(lambda y: y)(x)',
        '(t.sum if x.ndim else t.load)(x)',
        '[t.load][0]("local.pt")',
        'x.sum.__call__()',
        't.sum(x).__class__',
        'f"{open(\'local.pt\')}"',
    ]
    prefix = 'import torch as t\ndef hidden(x):\n    '
    bad_modules.extend(prefix + 'return ' + expr for expr in bad_expressions)
    bad_modules.extend(prefix + body for body in [
        'import os\n    return x',
        'reader = t._C.PyTorchFileReader\n    return reader("local.pt")',
        'alias = t\n    return alias.load("local.pt")',
        'fn = x.sum\n    return fn()',
        'fn = t.sum\n    return fn(x)',
        'x.sum = t.load\n    return x',
        'if False:\n        return t.load("local.pt")\n    return x',
        'def nested():\n        return open("local.pt")\n    return x',
    ])
    for source in bad_modules:
        with pytest.raises(AssertionError):
            _c5_check_loss_source(source)

    root = Path(__file__).resolve().parents[1]
    source_path = root / 'src' / 'chestxraylab' / 'losses.py'
    module = sys.modules['chestxraylab.losses']
    assert Path(module.__file__).resolve() == source_path.resolve()
    source = source_path.read_text(encoding='utf-8-sig')
    targets = torch.tensor([[1, 0, 1]] + [[0, 1, 1]] * 2 + [[0, 1, 0]] * 5)
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)
    _c5_check_loss_source(source)
    _assert_targets_unchanged(targets, original)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (3,)
        expected = torch.tensor([7.0, 1 / 7, 5 / 3], dtype=torch.float64)
        torch.testing.assert_close(weight.double(), expected, rtol=1e-6, atol=0.0)
    else:
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, targets)


@pytest.mark.parametrize('weighted', [False, True])
def test_c5_static_rejection_before_import(build_loss, monkeypatch, weighted):
    """驗收標準 5：兩模式均須在匯入與工廠呼叫前靜態拒絕禁止的相依。"""
    targets = torch.tensor([[1, 0], [0, 1], [0, 1]])
    criterion = build_loss(targets, weighted=weighted)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        torch.testing.assert_close(weight.double(), torch.tensor([2.0, 0.5], dtype=torch.float64))
    else:
        assert criterion.pos_weight is None
        _assert_unweighted_zero_logits(criterion, targets)

    source_path = Path(__file__).resolve().parents[1] / 'src' / 'chestxraylab' / 'losses.py'
    forbidden_source = 'import os\n'
    original_read = Path.read_text
    original_check = _c5_check_loss_source
    rejected = []
    calls = []

    def probe_read(path, *args, **kwargs):
        if path == source_path:
            return forbidden_source
        return original_read(path, *args, **kwargs)

    def probe_check(source):
        try:
            return original_check(source)
        except AssertionError as exc:
            rejected.append((source, exc))
            raise

    def probe_import(name, *args, **kwargs):
        calls.append(('import', name))
        pytest.fail('靜態拒絕前已嘗試匯入模組')

    def probe_factory(train_targets, *, weighted):
        calls.append(('factory', weighted))
        pytest.fail('靜態拒絕前已嘗試呼叫工廠')

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_text', probe_read)
        patch.setitem(globals(), '_c5_check_loss_source', probe_check)
        patch.setattr(importlib, 'import_module', probe_import)
        patch.setattr(sys.modules['chestxraylab.losses'], 'build_loss', probe_factory)
        fixture = globals()['build_loss'].__wrapped__(patch)
        try:
            with pytest.raises(AssertionError) as error:
                next(fixture)
        finally:
            fixture.close()
        assert rejected == [(forbidden_source, error.value)]
        assert calls == []


@pytest.mark.parametrize('weighted', [False, True])
def test_c5_binary_validation_tensor_spellings(build_loss, weighted):
    """驗收標準 5：允許純張量二元檢查的函式與方法拼寫，兩模式均建立正確的平均 BCE。"""
    from textwrap import dedent

    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1], [0, 1]])
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)
    _assert_targets_unchanged(targets, original)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (2,)
        expected = torch.tensor([4.0, 0.25], dtype=torch.float64)
        torch.testing.assert_close(weight.double(), expected, rtol=1e-6, atol=0.0)
    else:
        assert criterion.pos_weight is None

    logits = torch.zeros_like(targets, dtype=torch.float32)
    loss = criterion(logits, targets.float())
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log(2), rel=1e-6)

    # 僅將合法原始碼交給靜態檢查器，不執行片段。
    for expression in (
        'torch.isin(x, allowed)',
        'x.isin(allowed)',
        'torch.logical_xor(torch.eq(x, 0), torch.eq(x, 1))',
        'x.eq(0).logical_xor(x.eq(1))',
    ):
        source = dedent(f'''
            import torch

            def example(x: torch.Tensor, *, weighted: bool):
                if x.ndim != 2 or x.numel() == 0:
                    raise ValueError('shape')
                allowed = torch.tensor([0, 1], dtype=x.dtype, device=x.device)
                valid = {expression}
                if not torch.isfinite(x).all() or not valid.all():
                    raise ValueError('labels')
                if not weighted:
                    return torch.nn.BCEWithLogitsLoss(reduction='mean')
                positive = x.sum(dim=0, dtype=torch.float32)
                negative = torch.sub(x.size(0), positive)
                if positive.eq(0).any() or negative.eq(0).any():
                    raise ValueError('class')
                ratio = torch.true_divide(negative, positive)
                return torch.nn.BCEWithLogitsLoss(pos_weight=ratio, reduction='mean')
        ''')
        _c5_check_loss_source(source)


@pytest.mark.parametrize('weighted', [True, False])
def test_c5_tensor_arithmetic_and_factory_arguments(build_loss, monkeypatch, weighted):
    """驗收標準 5：允許反向減法與各種張量四則運算拼寫，並在監控下驗證正式工廠的呼叫介面。"""
    from textwrap import dedent

    for expression in (
        'torch.rsub(x, n)',
        'torch.add(-x, n)',
        'torch.sub(torch.mul(x, 0) + n, x)',
        'torch.subtract(torch.multiply(x, 0) + n, x)',
        'torch.div(n - x, 1)',
        'torch.divide(n - x, 1)',
        'torch.true_divide(n - x, 1)',
        '(n - x) * 1 / 1',
    ):
        _c5_check_loss_source(dedent(f'''
            import torch

            def example(train_targets, *, weighted):
                if not weighted:
                    return torch.nn.BCEWithLogitsLoss(reduction='mean')
                n = train_targets.size(0)
                x = train_targets.sum(dim=0, dtype=torch.float32)
                negative = {expression}
                return torch.nn.BCEWithLogitsLoss(pos_weight=negative / x, reduction='mean')
        '''))

    losses = sys.modules['chestxraylab.losses']
    factory = losses.build_loss
    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1]])
    original = targets.clone()

    def probe(train_targets, *, weighted):
        with pytest.raises(TypeError):
            factory(weighted=weighted)
        with pytest.raises(TypeError):
            factory(train_targets=train_targets)
        with pytest.raises(TypeError):
            factory(train_targets, weighted)
        with pytest.raises(TypeError):
            factory(train_targets, weighted=weighted, extra=True)
        with pytest.raises(TypeError):
            factory(train_targets, weighted, True)
        return factory(train_targets=train_targets, weighted=weighted)

    with monkeypatch.context() as patch:
        patch.setattr(losses, 'build_loss', probe)
        criterion = build_loss(targets, weighted=weighted)

    _assert_targets_unchanged(targets, original)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (2,)
        expected = torch.tensor([3.0, 1.0 / 3.0], dtype=torch.float64)
        torch.testing.assert_close(weight.double(), expected, rtol=1e-6, atol=0.0)
    else:
        assert criterion.pos_weight is None

    logits = torch.zeros_like(targets, dtype=torch.float32)
    loss = criterion(logits, targets.float())
    assert isinstance(loss, torch.Tensor)
    assert loss.is_floating_point()
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log(2), rel=1e-6)


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32, torch.float64])
def test_c3_constant_at_every_fourteen_class_column(build_loss, dtype):
    """驗收標準 3：逐欄驗證十四類全陰或全陽時的兩模式行為與輸入不變性。"""
    baseline = torch.tensor([[((row + col) % 2) for col in range(14)] for row in range(6)], dtype=dtype)
    original = baseline.clone()
    for weighted in (True, False):
        criterion = build_loss(baseline, weighted=weighted)
        _assert_targets_unchanged(baseline, original)
        assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
        assert criterion.reduction == 'mean'
        assert criterion.weight is None
        if weighted:
            weight = criterion.pos_weight
            assert isinstance(weight, torch.Tensor)
            assert weight.is_floating_point()
            assert weight.device == baseline.device
            assert weight.shape == (14,)
            torch.testing.assert_close(weight, torch.ones_like(weight), rtol=0, atol=0)
        else:
            assert criterion.pos_weight is None
            _assert_unweighted_zero_logits(criterion, baseline)

    for column in range(14):
        for constant in (0, 1):
            targets = baseline.clone()
            targets[:, column] = constant
            original = targets.clone()
            with pytest.raises(ValueError):
                build_loss(targets, weighted=True)
            _assert_targets_unchanged(targets, original)
            criterion = build_loss(targets, weighted=False)
            _assert_targets_unchanged(targets, original)
            assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
            assert criterion.reduction == 'mean'
            assert criterion.weight is None
            assert criterion.pos_weight is None
            _assert_unweighted_zero_logits(criterion, targets)


@pytest.mark.parametrize('weighted', [True, False])
def test_c5_all_arithmetic_tensor_methods_and_import_aliases(build_loss, weighted):
    """驗收標準 5：先驗證正式工廠，再逐一確認張量四則運算的方法、函式、運算子及合法匯入別名。"""
    from textwrap import dedent

    targets = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=torch.float32)
    original = targets.clone()
    criterion = build_loss(targets, weighted=weighted)
    _assert_targets_unchanged(targets, original)
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    assert criterion.reduction == 'mean'
    assert criterion.weight is None
    if weighted:
        weight = criterion.pos_weight
        assert isinstance(weight, torch.Tensor)
        assert weight.is_floating_point()
        assert weight.device == targets.device
        assert weight.shape == (2,)
        expected = torch.tensor([3.0, 1.0 / 3.0], dtype=torch.float64)
        torch.testing.assert_close(weight.double(), expected, rtol=1e-6, atol=0.0)
    else:
        assert criterion.pos_weight is None
    _assert_unweighted_zero_logits(criterion, targets)

    expressions = ['((n - x) + x * 0) / x']
    for name, left, right in (
        ('add', '-x', 'n'),
        ('sub', 'x * 0 + n', 'x'),
        ('subtract', 'x * 0 + n', 'x'),
        ('rsub', 'x', 'n'),
        ('mul', 'n - x', '1'),
        ('multiply', 'n - x', '1'),
        ('div', 'n - x', 'x'),
        ('divide', 'n - x', 'x'),
        ('true_divide', 'n - x', 'x'),
    ):
        suffix = '' if name in ('div', 'divide', 'true_divide') else ' / x'
        expressions.extend((
            f'({left}).{name}({right}){suffix}',
            f'torch.{name}({left}, {right}){suffix}',
            f't.{name}({left}, {right}){suffix}',
        ))

    for expression in expressions:
        _c5_check_loss_source(dedent(f'''
            import torch
            import torch as t
            from torch.nn import BCEWithLogitsLoss as BCE

            def example(train_targets, *, weighted):
                if not weighted:
                    return BCE(reduction='mean')
                n = train_targets.size(0)
                x = train_targets.sum(dim=0, dtype=t.float32)
                ratio = {expression}
                return BCE(pos_weight=ratio, reduction='mean')
        '''))
