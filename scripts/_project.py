"""接管既有專案的基準證據、保護檔案與正式任務依賴。"""
import hashlib
import json
from pathlib import Path
import re
import subprocess


def local(root, name):
    path = (root / name).resolve()
    if not name or Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise SystemExit(f"需提供專案內相對路徑：{name}")
    return path


def evidence(root, cfg):
    from _flow import git

    base = cfg.get("handoff", {})
    rev = base.get("revision")
    files = base.get("evidence", [])
    if not rev and not files:
        return
    if not re.fullmatch("[0-9a-f]{40,64}", rev or "") or not files:
        raise SystemExit("接管基準須指定完整 commit 與證據檔")
    if subprocess.run(["git", "merge-base", "--is-ancestor", rev, "HEAD"], cwd=root).returncode:
        raise SystemExit(f"接管基準不在目前歷史：{rev}")
    for name in files:
        if not local(root, name).is_file() or git("diff", "--name-only", rev, "--", name, cwd=root):
            raise SystemExit(f"基準證據有異動或遺失：{name}")
        git("ls-files", "--error-unmatch", "--", name, cwd=root)


def protected(cfg):
    names = set(cfg.get("handoff", {}).get("evidence", []))
    names.update(cfg.get("handoff", {}).get("protected", []))
    return names


def guard(root, cfg, changes):
    if not any(k in cfg for k in ("handoff", "jobs")):
        return
    names = protected(cfg) | {"ai-flow.toml", "AGENTS.md", "CLAUDE.md"}
    forbidden = {p.casefold() for p in names}
    for p in changes:
        if p.casefold() in forbidden or p.startswith(("prompts/", "scripts/")):
            raise SystemExit(f"保留現場，禁止變更受保護檔案：{p}")
    evidence(root, cfg)


def instructions(cfg):
    if not protected(cfg) and not cfg.get("jobs"):
        return ""
    names = "、".join(sorted(protected(cfg)))
    return (f"\n受保護檔案，禁止新增、修改或刪除：{names}。"
            "禁止啟動訓練、長任務、下載權重或評估官方 test。使用 uv run --locked python scripts/handoff.py --check 驗證一般回歸。")


def job_signature(root, rule):
    h = hashlib.sha256(json.dumps(rule, sort_keys=True).encode())
    for rel in [rule["script"], *rule.get("inputs", [])]:
        h.update(local(root, rel).read_bytes())
    return h.hexdigest()


def gates(root, cfg, tickets, completed):
    """Check requirements before model calls. The scheduler propagates dependency waits."""
    from _flow import ticket_path

    if not any(k in cfg for k in ("handoff", "jobs")):
        return {}
    evidence(root, cfg)
    waits = {}
    cache = {}
    for ticket in tickets:
        if completed(ticket):
            continue
        header = ticket_path(ticket, cfg).read_text(encoding="utf-8").split("\n## ", 1)[0]
        lines = [s.strip() for s in header.splitlines() if s.strip().startswith("需要任務")]
        if not lines:
            continue
        match = re.fullmatch(r"需要任務[：:]\s*([\w-]+(?:\s*[,，]\s*[\w-]+)*)", lines[0])
        if not match or len(lines) != 1:
            raise SystemExit(f"{ticket} 需要任務欄位格式錯誤")
        for name in re.split(r"\s*[,，]\s*", match[1]):
            if name not in cfg.get("jobs", {}):
                raise SystemExit(f"{ticket} 未設定的任務：{name}")
            if name not in cache:
                from jobs import outcome

                cache[name] = outcome(root, name, cfg["jobs"][name])
            if cache[name] != "通過":
                waits.setdefault(ticket, []).append(f"任務 {name} {cache[name]}")
    return {t: "、".join(notes) for t, notes in waits.items()}
