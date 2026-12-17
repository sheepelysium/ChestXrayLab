"""``train_step`` 的驗收測試（規格第 3.1 節）。使用者實作完成後這些測試要全部通過。

全部用小模型在 CPU 上跑；最後一個測試需要 GPU，沒有 GPU 時自動略過。
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from chestxraylab.train_step import train_step

LR = 0.1


class TinyModel(nn.Module):
    """兩層的小模型；``frozen`` 那一層模擬被凍結的骨幹。"""

    def __init__(self) -> None:
        super().__init__()
        self.frozen = nn.Linear(8, 8)
        self.head = nn.Linear(8, 3)
        self.frozen.requires_grad_(False)
        self.autocast_seen: list[bool] = []

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.autocast_seen.append(torch.is_autocast_enabled(images.device.type))
        return self.head(torch.relu(self.frozen(images.flatten(1))))


class SpyScaler(torch.amp.GradScaler):
    """記錄 ``scale``、``step``、``update`` 被呼叫的順序。"""

    def __init__(self) -> None:
        super().__init__("cpu", enabled=False)
        self.calls: list[str] = []

    def scale(self, outputs):
        self.calls.append("scale")
        return super().scale(outputs)

    def step(self, optimizer, *args, **kwargs):
        self.calls.append("step")
        return super().step(optimizer, *args, **kwargs)

    def update(self, new_scale=None):
        self.calls.append("update")
        return super().update(new_scale)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = TinyModel().train()
    images = torch.randn(16, 2, 2, 2)
    targets = (torch.rand(16, 3) > 0.5).float()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=LR)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return model, images, targets, criterion, optimizer, scaler


def _reference_update(model: TinyModel, images, targets, criterion) -> tuple[float, dict]:
    """用最直白的方式算一次 SGD 更新，回傳 (更新前的 loss, 更新後的參數)。"""
    clone = copy.deepcopy(model)
    loss = criterion(clone(images), targets)
    loss.backward()
    with torch.no_grad():
        for p in clone.parameters():
            if p.grad is not None:
                p -= LR * p.grad
    return loss.item(), {k: v.detach().clone() for k, v in clone.named_parameters()}


def test_returns_loss_as_python_float(setup) -> None:
    model, images, targets, criterion, optimizer, scaler = setup
    expected, _ = _reference_update(model, images, targets, criterion)
    loss = train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
    assert isinstance(loss, float)
    assert loss == pytest.approx(expected, rel=1e-5)


def test_updates_trainable_parameters_exactly_once(setup) -> None:
    model, images, targets, criterion, optimizer, scaler = setup
    _, expected = _reference_update(model, images, targets, criterion)
    train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
    for name, param in model.named_parameters():
        assert torch.allclose(param, expected[name], atol=1e-6), name


def test_frozen_parameters_do_not_change(setup) -> None:
    model, images, targets, criterion, optimizer, scaler = setup
    before = copy.deepcopy(model.frozen.state_dict())
    train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
    for name, value in model.frozen.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_leftover_gradients_do_not_leak_into_the_update(setup) -> None:
    model, images, targets, criterion, optimizer, scaler = setup
    _, expected = _reference_update(model, images, targets, criterion)
    for param in model.head.parameters():
        param.grad = torch.full_like(param, 1000.0)
    train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
    for name, param in model.named_parameters():
        assert torch.allclose(param, expected[name], atol=1e-6), name


def test_loss_goes_down_when_repeating_the_same_batch(setup) -> None:
    model, images, targets, criterion, optimizer, scaler = setup
    losses = [
        train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
        for _ in range(50)
    ]
    assert losses[-1] < losses[0]


def test_backward_and_update_go_through_the_scaler(setup) -> None:
    model, images, targets, criterion, optimizer, _ = setup
    scaler = SpyScaler()
    train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
    assert scaler.calls == ["scale", "step", "update"]


def test_autocast_is_off_when_amp_is_disabled(setup) -> None:
    model, images, targets, criterion, optimizer, scaler = setup
    train_step(model, images, targets, criterion, optimizer, scaler, use_amp=False)
    assert model.autocast_seen == [False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
def test_forward_runs_under_autocast_on_gpu(setup) -> None:
    model, images, targets, criterion, _, _ = setup
    model, images, targets = model.cuda(), images.cuda(), targets.cuda()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=LR)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    before = model.head.weight.detach().clone()
    loss = train_step(model, images, targets, criterion, optimizer, scaler, use_amp=True)
    assert model.autocast_seen == [True]
    assert isinstance(loss, float) and loss > 0
    assert not torch.equal(model.head.weight, before)
