"""M4 微調策略正式任務，限 jobs.py 在正式機啟動。"""

import argparse
import importlib
import json
import os
from dataclasses import asdict


def verify_result(root, config, result, micro_batch_size):
    """核對新組資源、選輪、權重與預測，確認可與 M3 配對。"""
    import numpy as np
    import torch
    from PIL import Image

    from chestxraylab.data import CLASSES
    from chestxraylab.dataset import load_split_frame
    from chestxraylab.evaluation import summarize, validation_thresholds

    base = json.loads((root / "reports/runs/weighted_probe/history.json").read_text("utf8"))
    run = root / "reports/runs" / config.name
    checkpoint = root / "checkpoints" / config.name
    history = json.loads((run / "history.json").read_text("utf8"))
    for field in (
        "classes",
        "pos_weight",
        "train_images",
        "val_images",
        "normalization",
        "device",
        "amp_enabled",
        "loss",
    ):
        if history[field] != base[field]:
            raise ValueError(f"與 M3 設定不一致：{field}")
    if (
        history != json.loads(json.dumps(result, allow_nan=False))
        or history["config"] != asdict(config)
        or (
            history["micro_batch_size"] != micro_batch_size
            or history["strategy"] != config.strategy
        )
    ):
        raise ValueError("M4 訓練紀錄或策略不符")
    best = max(history["history"], key=lambda row: row["val_macro_auroc"])
    if best["epoch"] != history["best_epoch"]:
        raise ValueError("最佳輪不符")
    for row in history["history"]:
        for key in ("train_seconds", "epoch_seconds", "gpu_peak_gb", "train_loss", "val_loss"):
            if not np.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"無效的逐輪紀錄：{key}")
    ck = torch.load(checkpoint / "best.pt", map_location="cpu", weights_only=True)
    expected = {"lora": 305678, "full": 86591246}[config.strategy]
    if (
        ck["config"] != asdict(config)
        or ck["epoch"] != best["epoch"]
        or list(ck["classes"]) != list(CLASSES)
        or history["trainable_parameters"] != expected
        or sum(p.numel() for p in ck["state"].values()) != expected
    ):
        raise ValueError("最佳權重或可訓練參數數量不符")
    labels = load_split_frame("val")[list(CLASSES)].to_numpy(dtype=np.int8)
    probs = np.load(checkpoint / "val_probs.npy", allow_pickle=False)
    metrics = summarize(labels, probs)
    if (
        metrics != history["best_metrics"]
        or metrics["macro_auroc"] != best["val_macro_auroc"]
        or metrics["macro_auroc"] != history["best_val_macro_auroc"]
        or validation_thresholds(labels, probs) != history["best_thresholds"]
    ):
        raise ValueError("預測、指標或閾值不符")
    with Image.open(run / "curves.png") as image:
        image.load()


def main():
    if not os.environ.get("AI_FLOW_JOB_RUN"):
        raise SystemExit("請由 scripts/jobs.py 管理正式訓練")
    from m4_preflight import M3_OUTPUTS, MICRO_BATCH_SIZE, ROOT, STRATEGIES, preflight, verify_probe

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=STRATEGIES)
    config = preflight(parser.parse_args().name)
    from chestxraylab.train import fit

    result = fit(config, micro_batch_size=MICRO_BATCH_SIZE)
    probe = importlib.import_module("07_train_weighted_probe")
    probe.check_baseline(ROOT, probe.BASELINE)
    verify_probe(ROOT, M3_OUTPUTS)
    verify_result(ROOT, config, result, MICRO_BATCH_SIZE)
    print(
        f"{config.name} 最佳輪 {result['best_epoch']}，"
        f"val macro AUROC {result['best_val_macro_auroc']:.6f}"
    )


if __name__ == "__main__":
    main()
