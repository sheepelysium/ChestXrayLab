"""驗證 Full 單變因實驗的設定和輸出隔離。"""

import importlib
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from chestxraylab.train import TrainConfig

job = importlib.import_module("scripts.09_full_lr")


def test_single_change(monkeypatch):
    probe = TrainConfig("weighted_probe", weighted=True)
    full = replace(probe, name="m4_full", strategy="full")
    original = {"config": asdict(full), "micro_batch_size": 16}
    adjusted = job.adjusted_config(probe, original, 16)
    assert adjusted == replace(full, name=job.NAME, backbone_lr=1e-5)
    with pytest.raises(ValueError):
        job.adjusted_config(probe, original, 32)
    original["config"]["lr"] = 0.01
    with pytest.raises(ValueError):
        job.adjusted_config(probe, original, 16)
    monkeypatch.delenv("AI_FLOW_JOB_RUN", raising=False)
    with pytest.raises(SystemExit, match="jobs.py"):
        job.main()


def test_isolation():
    jobs = tomllib.loads((Path(__file__).parents[1] / "ai-flow.toml").read_text("utf8"))["jobs"]
    rule = jobs[job.NAME]
    assert rule["home_only"]
    assert set(jobs["m4_full"]["tests"]) <= set(rule["tests"])
    assert set(rule["outputs"]) == {
        path.replace("m4_full", job.NAME) for path in jobs["m4_full"]["outputs"]
    }
    for name, existing in jobs.items():
        if name != job.NAME:
            assert set(existing["outputs"]).isdisjoint(rule["outputs"])
