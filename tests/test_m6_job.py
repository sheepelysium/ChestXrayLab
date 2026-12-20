"""M6 跨模組保護及分片回讀。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from chestxraylab.audit import tube_recall
from chestxraylab.data import CLASSES

spec = importlib.util.spec_from_file_location(
    "m6", Path(__file__).resolve().parents[1] / "scripts/13_m6.py"
)
m6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m6)


def test_tube_threshold_precision():
    scores = np.array([0.5, 0.75], np.float32)
    result = tube_recall(
        scores, [1, 0], ["p", "q"], threshold=float(np.nextafter(0.5, 1.0)), draws=5
    )
    assert result["tube"]["fn"] == 1
    assert result["no_tube"]["tp"] == 1
    assert result["difference"] == -1


def test_read_shards(tmp_path):
    p = np.zeros((2, 14), np.float32)
    p[1] = 1
    key = ("a", CLASSES[0])
    m6.save(tmp_path / "first.npz", ids=np.array(["b", "a"]), probs=p, map_1_0=np.ones((2, 2)))
    actual, maps = m6.read_shards(tmp_path, ["a", "b"], {key: []})
    np.testing.assert_array_equal(actual, p[::-1])
    np.testing.assert_array_equal(maps[key], np.ones((2, 2)))
    for keys in [["a"], ["a", "b", "c"], ["a", "a", "b"]]:
        with pytest.raises(ValueError):
            m6.read_shards(tmp_path, keys, {key: []})
    with pytest.raises(ValueError):
        m6.read_shards(tmp_path, ["a", "b"], {})
    m6.save(tmp_path / "second.npz", ids=np.array(["a"]), probs=p[:1])
    with pytest.raises(ValueError, match="重複"):
        m6.read_shards(tmp_path, ["a", "b"], {key: []})


def test_direct_execution_rejected(monkeypatch):
    monkeypatch.delenv("AI_FLOW_JOB_RUN", raising=False)
    monkeypatch.setattr(m6.sys, "argv", ["13_m6.py", "test"])
    with pytest.raises(ValueError, match="jobs.py"):
        m6.main()


def test_managed_process(monkeypatch):
    from types import SimpleNamespace

    state = dict(state="running", run="current", pid=101)
    monkeypatch.setattr(
        m6, "os", SimpleNamespace(name="nt", getpid=lambda: 102, getppid=lambda: 101)
    )
    monkeypatch.setattr(m6, "sys", SimpleNamespace(prefix="venv", base_prefix="base"))
    assert m6.managed_process(state, "current")
    assert m6.managed_process(dict(state, pid=102), "current")
    assert not m6.managed_process(state, "other")
    assert not m6.managed_process(dict(state, pid=103), "current")
    assert not m6.managed_process(dict(state, state="failed"), "current")
    m6.sys.prefix = "base"
    assert not m6.managed_process(state, "current")


def test_entry_without_val_or_after_partial_run(tmp_path):
    folder = tmp_path / "test"
    with pytest.raises(ValueError, match="同版 val"):
        m6.check_entry("test", folder, False)
    m6.check_entry("test", folder, True)
    folder.mkdir()
    with pytest.raises(ValueError, match="禁止重啟"):
        m6.check_entry("test", folder, True)


def test_fixture_stats():
    import pandas as pd

    y = np.tile([[0] * 14, [1] * 14], (4, 1))
    frame = pd.DataFrame(y, columns=CLASSES)
    frame[m6.IMAGE_COL] = list("abcdefgh")
    frame[m6.PATIENT_COL] = list("aabbccdd")
    frame[m6.VIEW_COL] = ["PA"] * 4 + ["AP"] * 4
    probs = {"A": y * 0.8, "B": 1 - y * 0.8, "C": y * 0.8, "V": np.full_like(y, 0.5, dtype=float)}
    thresholds = {k: np.full(14, 0.5) for k in probs}
    key = ("b", CLASSES[0])
    boxes = {key: [(0, 0, 512, 512)]}
    heat = {k: {key: np.eye(2)} for k in "ABC"}
    out = m6.stats(frame, probs, thresholds, boxes, heat, {"b": 1, "d": 0}, 5)
    assert out["AP"]["BA"]["macro_auroc"]["estimate"] == -1
    assert out["PA"]["V"]["columns"][0]["tp"] == 2
    assert out["tube"]["A"]["unannotated"] == 2
    assert out["localization"]["A"]["scores"][CLASSES[0]]["hits"] == 1
    assert out["all"]["A"]["patients"] == 4
    m6.json.dumps(out, allow_nan=False)


def test_cam_real_layout():
    from transformers import Dinov2Config, Dinov2Model

    config = Dinov2Config(
        image_size=28, patch_size=14, hidden_size=16, num_hidden_layers=1, num_attention_heads=2
    )
    model = m6.ChestXrayClassifier(Dinov2Model(config)).eval()
    pixels = torch.randn(2, 3, 28, 28)
    layer = next(m for n, m in model.named_modules() if n.endswith("layer.0.norm1"))
    with torch.no_grad():
        ref = model(pixels).sigmoid().numpy()
    actual, maps = m6.predict_with_maps(model, pixels, layer, [(0, 0), (0, 1), (1, 0)])
    np.testing.assert_allclose(actual, ref, atol=1e-6)
    assert all(v.shape == (2, 2) for v in maps.values())
