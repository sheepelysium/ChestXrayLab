"""驗證 Windows 同時讀取任務狀態時的有限重試。"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import jobs  # noqa: E402


@pytest.mark.parametrize("code", [5, 32])
def test_transient_conflict_only_retries_replace(tmp_path, monkeypatch, code):
    path = tmp_path / "state.json"
    jobs.store(path, {"heartbeat": 1})
    real = jobs.os.replace
    calls = []

    def conflict(src, dest):
        calls.append(src)
        assert json.loads(path.read_text()) == {"heartbeat": 1}
        if len(calls) <= 2:
            err = PermissionError("讀取中")
            err.winerror = code
            raise err
        real(src, dest)

    monkeypatch.setattr(jobs.os, "replace", conflict)
    monkeypatch.setattr(jobs.time, "sleep", lambda delay: None)
    jobs.store(path, {"heartbeat": 2})
    assert len(calls) == 3 and len(set(calls)) == 1
    assert json.loads(path.read_text()) == {"heartbeat": 2}


@pytest.mark.parametrize(("code", "count"), [(5, 8), (32, 8), (1314, 1)])
def test_permanent_failure_keeps_previous_state(tmp_path, monkeypatch, code, count):
    path = tmp_path / "state.json"
    jobs.store(path, {"heartbeat": 1})
    calls = []

    def conflict(src, dest):
        calls.append(src)
        err = PermissionError("無法寫入")
        err.winerror = code
        raise err

    monkeypatch.setattr(jobs.os, "replace", conflict)
    monkeypatch.setattr(jobs.time, "sleep", lambda delay: None)
    with pytest.raises(PermissionError):
        jobs.store(path, {"heartbeat": 2})
    assert len(calls) == count
    assert json.loads(path.read_text()) == {"heartbeat": 1}
