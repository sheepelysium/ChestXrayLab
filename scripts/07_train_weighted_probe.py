"""M3 加權 BCE。由家中正式機的 jobs.py 啟動，只使用已核對的本機權重。"""

import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
BASELINE = {
    "reports/runs/linear_probe/history.json": (
        "8186a3139aaec23db0dbf3aa6870db62aaf892c306bb3bfad985cff97c0a76fb"
    ),
    "reports/runs/linear_probe/curves.png": (
        "c7501f1a649ed60876bfde2bfa0236a0473ce378e9b8e459e4f81cb42303fb8f"
    ),
    "checkpoints/linear_probe/best.pt": (
        "e2025be310bfbd7042137412bb9296cd040d72fb206c2279a161f7eac0844df9"
    ),
    "checkpoints/linear_probe/val_probs.npy": (
        "00a9e65ad04ea76833e9c35d2e84f1df8b92b43e49fda280a3d23ee9ab9966ef"
    ),
}


def check_baseline(root, expected):
    for name, digest in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"M2 成果不符：{name}")


def preflight():
    from jobs import check_training_host

    check_training_host()
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("正式訓練須使用 Python 3.11")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE

    from chestxraylab.cache import CACHE_DIR
    from chestxraylab.data import CLASSES, IMAGE_COL, PATIENT_COL
    from chestxraylab.dataset import load_split_frame
    from chestxraylab.train import TrainConfig

    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    check_baseline(ROOT, BASELINE)
    base = json.loads((ROOT / "reports/runs/linear_probe/history.json").read_text(encoding="utf-8"))
    config = TrainConfig(name="weighted_probe", weighted=True)
    if base["classes"] != list(CLASSES) or base["config"] != {
        key: asdict(config)[key] if key != "name" else "linear_probe" for key in base["config"]
    }:
        raise ValueError("M2 類別順序或實驗設定不一致")
    cache = Path(HF_HUB_CACHE) / "models--facebook--dinov2-base"
    if (cache / "refs/main").read_text().strip() != REVISION:
        raise ValueError("DINOv2 版本不符")
    for name in ["config.json", "model.safetensors", "preprocessor_config.json"]:
        if not (cache / "snapshots" / REVISION / name).stat().st_size:
            raise ValueError(f"缺少權重或設定檔：{name}")
    train, val = (load_split_frame(split) for split in ("train", "val"))
    if (
        len(train) != 77706
        or len(val) != 8783
        or set(train[PATIENT_COL]).intersection(val[PATIENT_COL])
    ):
        raise ValueError("樣本數或病人隔離異常")
    files = {f.name for f in CACHE_DIR.iterdir() if f.suffix == ".png"}
    for frame in (train, val):
        if set(frame[IMAGE_COL]) - files:
            raise ValueError("缺少影像快取")
        counts = frame[list(CLASSES)].sum()
        if not ((counts > 0) & (counts < len(frame))).all():
            raise ValueError("存在無法評估的類別")
    print(f"預檢通過：train={len(train)} val={len(val)} GPU={torch.cuda.get_device_name(0)}")
    return config


def main():
    if not os.environ.get("AI_FLOW_JOB_RUN"):
        raise SystemExit("請由 scripts/jobs.py 管理正式訓練")
    config = preflight()
    from chestxraylab.train import fit

    result = fit(config)
    check_baseline(ROOT, BASELINE)
    print(
        f"最佳 epoch {result['best_epoch']}，val macro AUROC {result['best_val_macro_auroc']:.6f}"
    )


if __name__ == "__main__":
    main()
