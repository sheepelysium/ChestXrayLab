"""M5 RAD-DINO LoRA。由正式機 jobs.py 串行執行 B、C，只使用本機權重。"""

import argparse
import hashlib
import importlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
RAD = "microsoft/rad-dino"
WARNING = "預訓練看過全部 NIH 影像（含 val 與 test）"
B = "m5_rad_lora_518"
C = "m5_rad_lora_224"
LOW_B = "m5_rad_lora_518_single"
LOW_C = "m5_rad_lora_224_single"
# 影像邊長、訓練微批、驗證批量、每個 worker 的預取批數
SETTINGS = {B: (518, 8, 16, 1), C: (224, 16, 256, 2)}
SETTINGS.update({LOW_B: SETTINGS[B], LOW_C: SETTINGS[C]})
DIGESTS = {
    "config.json": ("89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede"),
    "preprocessor_config.json": (
        "c537fc995c30e2353f07253899618d60e9eae3d5f82473778602c007c6523b56"
    ),
    "model.safetensors": ("dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae"),
}
PROBE = {
    "reports/runs/m4_lora/history.json": (
        "27c79480e274b03557bf2185d9bc944921b62be92118f8fefe5d1d665f287bac"
    ),
    "reports/runs/m4_lora/curves.png": (
        "7d5e2a3207e0bc4c02517250885114d7fa0cc61ab19ee078043cf891975f15d2"
    ),
    "checkpoints/m4_lora/best.pt": (
        "2469327361a47fd50ac089690d55ce78ade94e78e1b1f64e618e05c44c43b8b7"
    ),
    "checkpoints/m4_lora/val_probs.npy": (
        "538ef1bbc29519d0a9cd6c43bd7b06be92b4995710899e6430766ca244c6a54b"
    ),
}


def verify_files(root, expected):
    for name, digest in expected.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"檔案摘要不符：{name}")


def experiment(name, baseline, reference):
    """從 A 組核對共用超參數，僅更換來源、解析度及記憶體設定。"""
    if name not in SETTINGS:
        raise ValueError("未知 M5 任務")
    a = replace(baseline, name="m4_lora", strategy="lora")
    if reference["config"] != asdict(a) or reference["micro_batch_size"] != 16:
        raise ValueError("A 組參數不符")
    size, micro, val, prefetch = SETTINGS[name]
    config = replace(a, name=name, backbone=RAD, input_size=size)
    if name in (LOW_B, LOW_C):
        # 在主行程同步組批，避免 Windows worker 建立大型共享映射。
        return replace(config, workers=0), {"micro_batch_size": micro, "val_batch_size": val}
    return config, {
        "micro_batch_size": micro,
        "val_batch_size": val,
        "prefetch_factor": prefetch,
    }


def preflight(name):
    from _flow import load_config
    from jobs import outcome
    from m4_preflight import M3_OUTPUTS, verify_probe

    baseline = importlib.import_module("07_train_weighted_probe").preflight()
    from huggingface_hub.constants import HF_HUB_CACHE

    from chestxraylab.models import load_normalization

    verify_probe(ROOT, M3_OUTPUTS)
    verify_files(ROOT, PROBE)
    previous = {C: B, LOW_C: LOW_B}.get(name)
    if previous and outcome(ROOT, previous, load_config()["jobs"][previous]) != "通過":
        raise ValueError("B 組尚未通過")
    cache = Path(HF_HUB_CACHE) / "models--microsoft--rad-dino"
    if (cache / "refs/main").read_text(encoding="utf8").strip() != REVISION:
        raise ValueError("RAD-DINO 版本不符")
    verify_files(cache / "snapshots" / REVISION, DIGESTS)
    if load_normalization(RAD) != ((0.5307,) * 3, (0.2583,) * 3):
        raise ValueError("RAD-DINO 正規化不符")
    reference = json.loads((ROOT / "reports/runs/m4_lora/history.json").read_text("utf8"))
    config, options = experiment(name, baseline, reference)
    for parent in ("reports/runs", "checkpoints"):
        folder = ROOT / parent / config.name
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"已有成果：{folder}")
    if config.workers == 0:
        import torch

        torch.set_num_threads(2)
        print("單行程組批，停用 worker 預取與共享映射")
    print(WARNING, REVISION, config, options)
    return config, options


def verify_result(config, options, result):
    import numpy as np
    import torch
    from PIL import Image

    from chestxraylab.data import CLASSES
    from chestxraylab.dataset import load_split_frame
    from chestxraylab.evaluation import summarize, validation_thresholds

    run = ROOT / "reports/runs" / config.name
    ck = ROOT / "checkpoints" / config.name
    saved = json.loads((run / "history.json").read_text("utf8"))
    base = json.loads((ROOT / "reports/runs/m4_lora/history.json").read_text("utf8"))
    expected = {
        k: base[k]
        for k in (
            "classes",
            "pos_weight",
            "strategy",
            "loss",
            "train_images",
            "val_images",
            "trainable_parameters",
            "amp_enabled",
            "device",
        )
    }
    expected.update(
        config=asdict(config),
        warning=WARNING,
        normalization={"mean": [0.5307] * 3, "std": [0.2583] * 3},
        **options,
    )
    if saved != json.loads(json.dumps(result, allow_nan=False)) or any(
        saved[k] != v for k, v in expected.items()
    ):
        raise ValueError("M5 設定或訓練紀錄不符")
    best = max(saved["history"], key=lambda x: x["val_macro_auroc"])
    state = torch.load(ck / "best.pt", map_location="cpu", weights_only=True)
    if (
        state["epoch"] != best["epoch"]
        or saved["best_epoch"] != best["epoch"]
        or state["config"] != asdict(config)
        or tuple(state["classes"]) != CLASSES
        or sum(p.numel() for p in state["state"].values()) != 305678
        or not all(torch.isfinite(p).all() for p in state["state"].values())
    ):
        raise ValueError("最佳輪或 LoRA 權重不符")
    y = load_split_frame("val")[list(CLASSES)].to_numpy(dtype=np.int8)
    probs = np.load(ck / "val_probs.npy", allow_pickle=False)
    metrics = summarize(y, probs)
    if (
        metrics != saved["best_metrics"]
        or metrics["macro_auroc"] != best["val_macro_auroc"]
        or metrics["macro_auroc"] != saved["best_val_macro_auroc"]
        or validation_thresholds(y, probs) != saved["best_thresholds"]
    ):
        raise ValueError("驗證分數與保存結果不符")
    with Image.open(run / "curves.png") as im:
        im.load()
    verify_files(ROOT, PROBE)


def main():
    if not os.environ.get("AI_FLOW_JOB_RUN"):
        raise SystemExit("請由 scripts/jobs.py 啟動")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SETTINGS)
    config, options = preflight(parser.parse_args().name)
    from chestxraylab.train import fit

    result = fit(config, **options)
    verify_result(config, options, result)
    print(config.name, result["best_epoch"], result["best_val_macro_auroc"], WARNING)


if __name__ == "__main__":
    main()
