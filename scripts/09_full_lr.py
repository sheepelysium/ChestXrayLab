"""M4 事後敏感度分析。只改 Full 骨幹學習率，須另行授權。"""

import importlib
import json
import os
from dataclasses import asdict, replace

NAME = "m4_full_lr_1e_minus5"


def adjusted_config(baseline, original, micro_batch_size):
    """以原始 Full 設定為對照，禁止同步改動排程或其他訓練設定。"""
    full = replace(baseline, name="m4_full", strategy="full")
    if (
        original["config"] != asdict(full)
        or full.backbone_lr != 1e-4
        or original["micro_batch_size"] != micro_batch_size
    ):
        raise ValueError("與原始 Full 對照設定不符")
    return replace(full, name=NAME, backbone_lr=1e-5)


def preflight():
    from _flow import load_config
    from jobs import outcome
    from m4_preflight import M3_OUTPUTS, MICRO_BATCH_SIZE, ROOT, verify_probe

    baseline = importlib.import_module("07_train_weighted_probe").preflight()
    verify_probe(ROOT, M3_OUTPUTS)
    if outcome(ROOT, "m4_full", load_config()["jobs"]["m4_full"]) != "通過":
        raise ValueError("原始 Full 任務未通過")
    path = ROOT / "reports/runs/m4_full/history.json"
    config = adjusted_config(baseline, json.loads(path.read_text("utf8")), MICRO_BATCH_SIZE)
    for parent in ("reports/runs", "checkpoints"):
        folder = ROOT / parent / NAME
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"已有成果：{folder}")
    return config


def main():
    if not os.environ.get("AI_FLOW_JOB_RUN"):
        raise SystemExit("請由 scripts/jobs.py 管理正式訓練")
    config = preflight()
    from m4_preflight import M3_OUTPUTS, MICRO_BATCH_SIZE, ROOT, verify_probe

    from chestxraylab.train import fit

    result = fit(config, micro_batch_size=MICRO_BATCH_SIZE)
    probe = importlib.import_module("07_train_weighted_probe")
    probe.check_baseline(ROOT, probe.BASELINE)
    verify_probe(ROOT, M3_OUTPUTS)
    importlib.import_module("08_train_m4").verify_result(ROOT, config, result, MICRO_BATCH_SIZE)


if __name__ == "__main__":
    main()
