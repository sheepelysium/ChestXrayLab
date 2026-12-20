"""M4 正式機唯讀預檢。沿用 M3 設定並核對歷史成果。"""

import hashlib
import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M3_OUTPUTS = {
    "reports/runs/weighted_probe/history.json": (
        "dd273b979863f99ecb0ac480df42948d782a8d8afdbce558ace3a65f80b5037c"
    ),
    "reports/runs/weighted_probe/curves.png": (
        "eb0263d59053845623c06fdf0dc71a7fb471a18a98d24bf97afd9c278fc0acf1"
    ),
    "checkpoints/weighted_probe/best.pt": (
        "1534c7b7ee6c51887108e694ee502898f9c73338553e6030862b0df08f0b8d83"
    ),
    "checkpoints/weighted_probe/val_probs.npy": (
        "72a39586f3fe5e66c4b12e1699f9d23ffc1edc3c3f379e7b18fa8391a58f99b2"
    ),
}
STRATEGIES = {"m4_lora": "lora", "m4_full": "full"}
MICRO_BATCH_SIZE = 16


def verify_probe(root, expected):
    """逐檔驗證 M3 原始產物，包括預測與分類頭。"""
    for name, digest in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"M3 成果不符：{name}")


def experiment(name, baseline, history):
    """沿用原始設定，僅替換策略和輸出名稱。"""
    if name not in STRATEGIES:
        raise ValueError("未定義的 M4 任務")
    if history["config"] != asdict(baseline) or history["loss"] != "weighted_bce":
        raise ValueError("M3 正式設定不符")
    return replace(baseline, name=name, strategy=STRATEGIES[name])


def preflight(name):
    """核對主機、切分、快取、離線權重及 M2、M3 成果。"""
    probe = importlib.import_module("07_train_weighted_probe")
    baseline = probe.preflight()
    verify_probe(ROOT, M3_OUTPUTS)
    path = ROOT / "reports/runs/weighted_probe/history.json"
    config = experiment(name, baseline, json.loads(path.read_text(encoding="utf-8")))
    for parent in ("reports/runs", "checkpoints"):
        folder = ROOT / parent / config.name
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"已有檔案，拒絕覆寫：{folder}")
    return config


if __name__ == "__main__":
    for job in STRATEGIES:
        print(preflight(job), "微批次", MICRO_BATCH_SIZE)
