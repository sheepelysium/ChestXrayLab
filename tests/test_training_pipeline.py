"""資料讀取、增強、模型、指標與早停的測試（用合成資料，不需要原始影像與預訓練權重）。"""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from chestxraylab.data import CLASSES, IMAGE_COL
from chestxraylab.dataset import ChestXrayDataset
from chestxraylab.metrics import macro_auroc, per_class_auroc
from chestxraylab.models import ChestXrayClassifier
from chestxraylab.train import EarlyStopping
from chestxraylab.transforms import build_transform

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _gray(seed: int = 0, size: int = 512) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(size, size), dtype=np.uint8), mode="L")


class FakeBackbone(nn.Module):
    """介面與 transformers 的骨幹相同的小模型；含 Dropout 以便檢查 eval 模式。"""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.proj = nn.Linear(3, 4)
        self.drop = nn.Dropout(0.5)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(pooler_output=self.drop(self.proj(pixel_values.mean(dim=(2, 3)))))


@pytest.mark.parametrize("train", [True, False])
def test_transform_output_shape_and_channels(train: bool) -> None:
    out = build_transform(train=train, mean=MEAN, std=STD)(_gray())
    assert out.shape == (3, 224, 224)
    assert out.dtype == torch.float32
    # 三個色版來自同一張灰階圖，還原正規化後應該相同。
    restored = out * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    assert torch.allclose(restored[0], restored[1], atol=1e-5)
    assert torch.allclose(restored[0], restored[2], atol=1e-5)


def test_eval_transform_is_deterministic_and_train_is_not() -> None:
    image = _gray()
    evaluate = build_transform(train=False, mean=MEAN, std=STD)
    assert torch.equal(evaluate(image), evaluate(image))
    augment = build_transform(train=True, mean=MEAN, std=STD)
    assert not torch.equal(augment(image), augment(image))


def test_transform_can_be_pickled_for_dataloader_workers() -> None:
    pickle.dumps(build_transform(train=True, mean=MEAN, std=STD))


def test_dataset_returns_only_image_and_labels(tmp_path: Path) -> None:
    names = ["b.png", "a.png"]
    for i, name in enumerate(names):
        _gray(i, size=64).save(tmp_path / name)
    frame = pd.DataFrame(
        {IMAGE_COL: names, "patient_id": ["7", "9"], "view_position": ["PA", "AP"]}
    )
    for i, label in enumerate(CLASSES):
        frame[label] = [int(i == 0), int(i == 13)]
    dataset = ChestXrayDataset(
        frame, build_transform(train=False, mean=MEAN, std=STD, size=32), image_dir=tmp_path
    )
    assert len(dataset) == 2
    item = dataset[0]
    assert len(item) == 2
    image, labels = item
    assert image.shape == (3, 32, 32)
    assert labels.dtype == torch.float32
    assert labels.tolist() == [1.0] + [0.0] * 13
    assert dataset[1][1].tolist() == [0.0] * 13 + [1.0]


def test_frozen_backbone_has_no_trainable_parameters_and_stays_in_eval() -> None:
    model = ChestXrayClassifier(FakeBackbone(), num_classes=14)
    model.freeze_backbone()
    model.train()
    assert not model.backbone.training
    assert model.head.training
    assert {id(p) for p in model.trainable_parameters()} == {id(p) for p in model.head.parameters()}
    images = torch.randn(5, 3, 8, 8)
    logits = model(images)
    assert logits.shape == (5, 14)
    assert torch.equal(logits, model(images))
    logits.sum().backward()
    assert model.backbone.proj.weight.grad is None
    assert model.head.weight.grad is not None


def test_per_class_and_macro_auroc() -> None:
    targets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    scores = np.array([[0.1, 0.9], [0.2, 0.1], [0.8, 0.8], [0.9, 0.2]])
    result = per_class_auroc(targets, scores, ("good", "bad"))
    assert result == {"good": 1.0, "bad": 0.0}
    assert macro_auroc(targets, scores) == pytest.approx(0.5)


def test_auroc_is_nan_and_macro_raises_when_a_class_has_one_label() -> None:
    targets = np.array([[0, 0], [1, 0]])
    scores = np.array([[0.1, 0.5], [0.9, 0.5]])
    assert np.isnan(per_class_auroc(targets, scores, ("a", "b"))["b"])
    with pytest.raises(ValueError, match="macro AUROC"):
        macro_auroc(targets, scores)


def test_early_stopping_tracks_best_and_stops_after_patience() -> None:
    stopper = EarlyStopping(patience=2)
    assert stopper.update(0.70, 1) is True
    assert stopper.update(0.69, 2) is False
    assert not stopper.should_stop
    assert stopper.update(0.72, 3) is True
    assert stopper.update(0.72, 4) is False
    assert stopper.update(0.71, 5) is False
    assert stopper.should_stop
    assert (stopper.best, stopper.best_epoch) == (0.72, 3)
