"""M5 入口的合成設定、權重完整性及任務隔離。"""

import hashlib
import importlib
import tomllib
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from chestxraylab.train import TrainConfig

job = importlib.import_module("scripts.12_rad_lora")


@pytest.mark.parametrize(
    ("name", "size", "micro", "val", "prefetch"), [(job.B, 518, 8, 16, 1), (job.C, 224, 16, 256, 2)]
)
def test_rad_settings(name, size, micro, val, prefetch):
    probe = TrainConfig("weighted_probe", weighted=True)
    a = replace(probe, name="m4_lora", strategy="lora")
    ref = {"config": asdict(a), "micro_batch_size": 16}
    config, opts = job.experiment(name, probe, ref)
    assert config == replace(a, name=name, backbone="microsoft/rad-dino", input_size=size)
    assert opts == dict(micro_batch_size=micro, val_batch_size=val, prefetch_factor=prefetch)
    ref["config"]["weighted"] = False
    with pytest.raises(ValueError):
        job.experiment(name, probe, ref)


def test_rad_guard(tmp_path, monkeypatch):
    monkeypatch.delenv("AI_FLOW_JOB_RUN", raising=False)
    with pytest.raises(SystemExit, match="jobs.py"):
        job.main()
    p = tmp_path / "data"
    p.write_bytes(b"ok")
    hashes = {"data": hashlib.sha256(b"ok").hexdigest()}
    job.verify_files(tmp_path, hashes)
    p.write_bytes(b"no")
    with pytest.raises(ValueError):
        job.verify_files(tmp_path, hashes)


def test_rad_isolation():
    jobs = tomllib.loads((Path(__file__).parents[1] / "ai-flow.toml").read_text("utf8"))["jobs"]
    for name in (job.B, job.C):
        rule = jobs[name]
        assert rule["home_only"] and rule["args"] == [name]
        assert set(jobs["m4_lora"]["tests"]) <= set(rule["tests"])
        assert "acceptance/test_t11.py" in rule["tests"]
        assert set(rule["outputs"]) == {p.replace("m4_lora", name) for p in job.PROBE}
        for other, value in jobs.items():
            if name != other:
                assert set(value["outputs"]).isdisjoint(rule["outputs"])


@pytest.mark.parametrize(("normal", "single"), [(job.B, job.LOW_B), (job.C, job.LOW_C)])
def test_single_process_recovery(normal, single):
    probe = TrainConfig("weighted_probe", weighted=True)
    ref = {
        "config": asdict(replace(probe, name="m4_lora", strategy="lora")),
        "micro_batch_size": 16,
    }
    before, options = job.experiment(normal, probe, ref)
    after, new_options = job.experiment(single, probe, ref)
    assert after == replace(before, name=single, workers=0)
    assert new_options == {k: v for k, v in options.items() if k != "prefetch_factor"}
    jobs = tomllib.loads((Path(__file__).parents[1] / "ai-flow.toml").read_text("utf8"))["jobs"]
    rule = jobs[single]
    assert rule["home_only"] and rule["args"] == [single]
    assert rule["tests"] == jobs[normal]["tests"]
    assert rule["outputs"] == [p.replace(normal, single) for p in jobs[normal]["outputs"]]
    for other, value in jobs.items():
        if single != other:
            assert set(value["outputs"]).isdisjoint(rule["outputs"])
