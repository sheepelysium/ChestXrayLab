"""列出既有基準、未提交工作、任務與票券。不啟動模型或訓練。"""
import argparse
import json

import autopilot
from _flow import ROOT, flow_worktree_changes, git, load_config
from _project import evidence, gates
from jobs import outcome


def inspect(check=False):
    cfg = load_config()
    evidence(ROOT, cfg)
    pending = autopilot.pending_tickets(cfg)
    deps = autopilot.preflight(pending, cfg)
    waiting = gates(ROOT, cfg, pending, autopilot.has_feat_commit)
    for ticket in pending:
        blocked = [d for d in deps[ticket] if d in waiting]
        if blocked:
            waiting[ticket] = "等待 " + "、".join(blocked)
    result = {
        "head": git("rev-parse", "HEAD", cwd=ROOT),
        "branch": git("branch", "--show-current", cwd=ROOT),
        "baseline": cfg.get("handoff", {}).get("revision"),
        "evidence": cfg.get("handoff", {}).get("evidence", []),
        "changes": flow_worktree_changes(),
        "tests": sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").rglob("test_*.py")),
        "jobs": {name: outcome(ROOT, name, rule) for name, rule in cfg.get("jobs", {}).items()},
        "pending": pending, "waiting": waiting,
        "independent": [t for t in pending if t not in waiting],
        "regressions": autopilot.checked_baseline() if check else None,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="執行完整專案回歸與已完成票的鎖定測試")
    args = parser.parse_args()
    result = inspect(args.check)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["regressions"]:
        raise SystemExit(1)
