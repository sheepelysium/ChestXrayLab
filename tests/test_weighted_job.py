"""M3 正式入口與輸出隔離，僅用合成資料。"""

import hashlib
import importlib
import tomllib
from pathlib import Path

import pytest

from chestxraylab import train

job = importlib.import_module("scripts.07_train_weighted_probe")


def test_baseline_digest_and_job_boundaries(tmp_path, monkeypatch):
    (tmp_path / "data").write_bytes(b"valid")
    expected = {"data": hashlib.sha256(b"valid").hexdigest()}
    job.check_baseline(tmp_path, expected)
    (tmp_path / "data").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="M2"):
        job.check_baseline(tmp_path, expected)
    monkeypatch.delenv("AI_FLOW_JOB_RUN", raising=False)
    with pytest.raises(SystemExit, match="jobs.py"):
        job.main()
    jobs = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "ai-flow.toml").read_text(encoding="utf8")
    )["jobs"]
    assert jobs["weighted_probe"]["home_only"]
    assert set(jobs["linear_probe"]["outputs"]) == set(job.BASELINE)
    assert set(jobs["weighted_probe"]["outputs"]) == {
        p.replace("linear_probe", "weighted_probe") for p in job.BASELINE
    }


@pytest.mark.parametrize("name", ["LINEAR_PROBE", "linear_probe.", "Weighted_Probe "])
def test_windows_alias_rejected_before_io(name, monkeypatch):
    monkeypatch.setattr(train, "load_normalization", lambda *_: pytest.fail("不該載入模型"))
    with pytest.raises(ValueError, match="正式實驗設定"):
        train.fit(train.TrainConfig(name=name, strategy="full"))
