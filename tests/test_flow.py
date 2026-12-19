"""僅用暫存檔與本機測試驗證接管、任務與角色限制。"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import _flow  # noqa: E402
import _project  # noqa: E402
import jobs  # noqa: E402
import run_agent  # noqa: E402


def test_baseline_fails_on_unimplemented_code(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_missing.py").write_text(
        "def test_incomplete():\n    raise NotImplementedError('TODO" + "(human)')\n",
        encoding="utf-8",
    )
    assert "exit 1" in _flow.project_test_error(tmp_path)


def test_dependencies_still_require_verified_job(tmp_path, monkeypatch):
    monkeypatch.setattr(_flow, "ROOT", tmp_path)
    cfg = {"spec": {"ticket_path": "{ticket}.md"}, "jobs": {"probe": {}}}
    ticket = tmp_path / "T01.md"
    ticket.write_text("# T01\n依賴: 無\n需要任務: probe\n", encoding="utf-8")
    assert _project.gates(tmp_path, cfg, ["T01"], bool) == {}
    assert _project.gates(tmp_path, cfg, ["T01"], lambda _: False) == {"T01": "任務 probe idle"}
    ticket.write_text("# T01\n需要任務: unknown\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="未設定"):
        _project.gates(tmp_path, cfg, ["T01"], lambda _: False)


def test_protection_and_provider_scope():
    cfg = _flow.load_config()
    assert "learning" not in cfg
    protected = _project.protected(cfg)
    assert {"DEV_SPEC.md", "tests/test_train_step.py", "data/splits/split_v1.csv"} <= protected
    for name in ("train_step", "losses", "lora"):
        assert f"src/chestxraylab/{name}.py" not in protected
    for name in ("scripts/jobs.py", "ai-flow.toml", "tests/test_train_step.py"):
        with pytest.raises(SystemExit, match="受保護"):
            _project.guard(ROOT, cfg, [name])
    for role in cfg["roles"]:
        run_agent.check_roles(cfg, role)
    cmd = cfg["agents"][cfg["roles"]["verifier"]]["cmd"]
    assert {"gpt-6.3-astra", 'model_reasoning_effort="low"', "read-only"} <= set(cmd)
    cfg["roles"]["implementer"] = "claude"
    with pytest.raises(SystemExit):
        run_agent.check_roles(cfg, "implementer")
    cfg["roles"]["implementer"] = "codex"
    cfg["handoff"].pop("gpt_only")
    with pytest.raises(SystemExit):
        run_agent.check_roles(cfg, "verifier")


def test_training_host_and_skipped_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "git", lambda *args, **kwargs: "")
    with pytest.raises(SystemExit, match="正式訓練機"):
        jobs.check_training_host()
    with pytest.raises(SystemExit, match="缺少"):
        jobs.check_tests(tmp_path, [])
    path = tmp_path / "test_required.py"
    path.write_text(
        "import pytest\ndef test_ok(): pass\ndef test_required(): pytest.skip('missing')\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="未全部通過"):
        jobs.check_tests(tmp_path, [path.name])


def test_changed_artifacts_or_inputs_invalidate_success(tmp_path):
    rule = {"script": "job.py", "inputs": ["code.py"], "outputs": ["result"]}
    for name in ("job.py", "code.py", "result"):
        (tmp_path / name).write_text("original", encoding="utf-8")
    folder = jobs.directory(tmp_path, "probe")
    folder.mkdir(parents=True)
    jobs.store(
        folder / "state.json",
        {
            "state": "success",
            "signature": _project.job_signature(tmp_path, rule),
            "outputs": jobs.outputs(tmp_path, rule),
        },
    )
    assert jobs.outcome(tmp_path, "probe", rule) == "通過"
    (tmp_path / "code.py").write_text("changed", encoding="utf-8")
    assert jobs.outcome(tmp_path, "probe", rule) != "通過"
    (tmp_path / "code.py").write_text("original", encoding="utf-8")
    (tmp_path / "result").unlink()
    assert jobs.outcome(tmp_path, "probe", rule) != "通過"
