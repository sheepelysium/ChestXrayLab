"""M4 解析度敏感度分析。只改 LoRA 輸入解析度，限 train 與 val。"""

import importlib
import json
import os
from dataclasses import asdict, replace

NAME = "m4_lora_336"


def adjusted_config(baseline, original, micro_batch_size):
    """與 224 px LoRA 使用相同超參數及微批次。"""
    lora = replace(baseline, name="m4_lora", strategy="lora")
    if (
        original["config"] != asdict(lora)
        or lora.input_size != 224
        or original["micro_batch_size"] != micro_batch_size
    ):
        raise ValueError("與原始 LoRA 對照設定不符")
    return replace(lora, name=NAME, input_size=336)


def preflight():
    from _flow import load_config
    from jobs import outcome
    from m4_preflight import M3_OUTPUTS, MICRO_BATCH_SIZE, ROOT, verify_probe

    baseline = importlib.import_module("07_train_weighted_probe").preflight()
    verify_probe(ROOT, M3_OUTPUTS)
    if outcome(ROOT, "m4_lora", load_config()["jobs"]["m4_lora"]) != "通過":
        raise ValueError("原始 LoRA 任務未通過")
    path = ROOT / "reports/runs/m4_lora/history.json"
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
