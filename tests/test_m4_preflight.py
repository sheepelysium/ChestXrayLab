"""合成驗證 M4 設定與成果保護。"""

import hashlib
from dataclasses import asdict, replace

import pytest

from chestxraylab.train import TrainConfig
from scripts import m4_preflight as m4


@pytest.mark.parametrize(("name", "strategy"), [("m4_full", "full"), ("m4_lora", "lora")])
def test_m4_config(name, strategy):
    base = TrainConfig("weighted_probe", weighted=True)
    history = {"config": asdict(base), "loss": "weighted_bce"}
    assert m4.experiment(name, base, history) == replace(base, name=name, strategy=strategy)
    with pytest.raises(ValueError, match="未定義"):
        m4.experiment("weighted_probe", base, history)
    history["config"]["batch_size"] = 16
    with pytest.raises(ValueError, match="設定"):
        m4.experiment(name, base, history)


def test_m3_digest(tmp_path):
    path = tmp_path / "probe"
    path.write_bytes(b"original")
    manifest = {path.name: hashlib.sha256(b"original").hexdigest()}
    m4.verify_probe(tmp_path, manifest)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="M3"):
        m4.verify_probe(tmp_path, manifest)
