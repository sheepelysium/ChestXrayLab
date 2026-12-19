"""工程程式不得留下人工佔位符，資料與產物必須排除在版控外。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "TODO" + "(human)"


def test_no_human_placeholders() -> None:
    offenders = []
    for folder in ("src", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if MARKER in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_no_raw_data_tracked_paths_in_gitignore() -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for needed in ("data/raw/", "data/cache/", "data/external/", "checkpoints/", ".env"):
        assert needed in ignore
