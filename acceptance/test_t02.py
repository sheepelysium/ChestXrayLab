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


@pytest.fixture
def build_loss(monkeypatch):
    """分別監控正式模組首次載入與每次工廠呼叫，包括例外路徑。"""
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
            blocker = forbidden(f'{owner.__name__}.{name}', dependency)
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


@pytest.mark.parametrize('dtype', [torch.int64, torch.float32])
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

    entries = [(_io, 'open_code'), (io, 'open_code'), (_io, 'open'), (_io, 'FileIO'), (torch.autograd, 'grad')]
    entries.extend([
        (os, 'open'), (os, 'fdopen'), (os, 'read'),
        (sys.modules[os.name], 'open'), (sys.modules[os.name], 'read'),
        *[(mod, name) for mod in (sqlite3, sqlite3.dbapi2, _sqlite3) for name in ('connect', 'Connection')],
    ])
    entries.extend(
        (cls, 'step') for cls in vars(torch.optim).values()
        if isinstance(cls, type) and cls is not torch.optim.Optimizer
        and issubclass(cls, torch.optim.Optimizer)
    )

    for owner, name in entries:
        entry = f'{owner.__name__}.{name}'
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
