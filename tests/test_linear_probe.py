"""合成小張量驗證 M2 產物的一致性。不要讀取影像、權重或正式實驗目錄。"""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from chestxraylab import dataset, train
from chestxraylab.data import CLASSES, IMAGE_COL, PATIENT_COL


def test_loader_rejects_test_before_reading(monkeypatch):
    monkeypatch.setattr(train, "load_split_frame", lambda _: pytest.fail("不應讀取"))
    with pytest.raises(ValueError, match="train 或 val"):
        train.make_loader("test", train.TrainConfig("trial"), (), ())


def test_metadata_must_match_locked_patients(monkeypatch):
    frame = pd.DataFrame({IMAGE_COL: ["a"], PATIENT_COL: ["1"], "split": ["val"]})
    monkeypatch.setattr(dataset, "load_split", lambda: frame)
    monkeypatch.setattr(dataset, "load_metadata", lambda: frame.assign(patient_id="2"))
    with pytest.raises(ValueError, match="病人"):
        dataset.load_split_frame("val")


def test_prevent_invalid_or_duplicate_run(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(train, "CHECKPOINT_DIR", tmp_path)
    for config in (
        train.TrainConfig("linear_probe", limit=20),
        train.TrainConfig("probe", seed=43),
        train.TrainConfig("../escape"),
        train.TrainConfig("trial", patience=0),
    ):
        with pytest.raises(ValueError):
            train.fit(config)
    (tmp_path / "probe").mkdir()
    saved = tmp_path / "probe" / "best.pt"
    saved.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        train.fit(train.TrainConfig("probe"))
    assert saved.read_bytes() == b"existing"


def test_synthetic_checkpoint_probabilities_curves_and_early_stop(tmp_path, monkeypatch):
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(1, 1, bias=False).requires_grad_(False)
            self.head = nn.Linear(1, len(CLASSES))
            with torch.no_grad():
                self.backbone.weight.fill_(1)
                self.head.weight.fill_(1)
                self.head.bias.zero_()

        def forward(self, x):
            return self.head(self.backbone(x))

        def trainable_parameters(self):
            return list(self.head.parameters())

    x = torch.tensor([[-1.0], [1.0]])
    y = torch.tensor([[0.0], [1.0]]).expand(-1, len(CLASSES))
    seen = []

    def loader(split, *_):
        seen.append(split)
        return DataLoader(TensorDataset(x, y), batch_size=2)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "load_normalization", lambda _: ((0.0,), (1.0,)))
    monkeypatch.setattr(train, "make_loader", loader)
    monkeypatch.setattr(train, "build_linear_probe", lambda _: Probe())
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train, "CHECKPOINT_DIR", tmp_path / "weights")
    train.fit(train.TrainConfig("fixture", patience=1, max_epochs=4))
    assert seen == ["train", "val"]
    run = tmp_path / "runs" / "fixture"
    data = json.loads((run / "history.json").read_text(encoding="utf-8"))
    assert data["best_epoch"] == 1 and data["stopped_early"] and len(data["history"]) == 2
    assert data["trainable_parameters"] == 28 and data["total_parameters"] == 29
    assert data["history"][0]["val_loss"] > data["history"][1]["val_loss"]
    assert (run / "curves.png").read_bytes().startswith(b"\x89PNG")
    weights = tmp_path / "weights" / "fixture"
    best = torch.load(weights / "best.pt", map_location="cpu", weights_only=True)
    assert best["epoch"] == 1 and tuple(best["classes"]) == CLASSES
    assert set(best["state"]) == {"head.bias", "head.weight"}
    logits = x @ best["state"]["head.weight"].T + best["state"]["head.bias"]
    probs = np.load(weights / "val_probs.npy")
    np.testing.assert_allclose(probs, torch.sigmoid(logits).numpy(), rtol=1e-6)
    # AdamW 首步斜率增加 0.001。對稱輸入取 logit 差，消去小梯度造成的偏置。
    contrast = torch.logit(torch.from_numpy(probs[1])) - torch.logit(torch.from_numpy(probs[0]))
    torch.testing.assert_close(contrast, torch.full_like(contrast, 2.002), atol=1e-6, rtol=0)
