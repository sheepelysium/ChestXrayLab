"""M6 已確認版本的一次性離線評估，只從 jobs.py 進入。"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from torch.utils.data import DataLoader
from transformers import AutoModel

from chestxraylab.audit import tube_recall, view_baseline
from chestxraylab.cam import predict_with_maps
from chestxraylab.data import (
    CLASSES,
    IMAGE_COL,
    PATIENT_COL,
    VIEW_COL,
    load_bboxes,
    load_drain_annotations,
)
from chestxraylab.dataset import ChestXrayDataset, load_split_frame
from chestxraylab.evaluation import summarize, validation_thresholds
from chestxraylab.group_metrics import group_metrics
from chestxraylab.localization import pointing_game
from chestxraylab.lora import configure_strategy
from chestxraylab.models import ChestXrayClassifier
from chestxraylab.restore import restore_trainable
from chestxraylab.train import seed_everything
from chestxraylab.transforms import build_transform

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".cache/m6"
LABEL = CLASSES.index("Pneumothorax")
DINO = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
RAD = "110cbc18d5133582e320b43d53bf5c44e410c936"
VERSIONS = {"A": "m4_lora", "B": "m5_rad_lora_518_single", "C": "m5_rad_lora_224_single"}
PAIRS = ("BA", "CA", "BC")
WARNING = "RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, **arrays):
    """同磁碟先寫暫存，任務目錄保證單次建立。"""
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def write_json(path, data):
    content = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".partial")
    with tmp.open("x", encoding="utf8") as stream:
        stream.write(content)
    tmp.replace(path)


def verify(path, expected):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"雜湊不符 {path.name}")


def inputs(key):
    name = VERSIONS[key]
    history = ROOT / "reports/runs" / name / "history.json"
    ck = ROOT / "checkpoints" / name
    paths = [history, ck / "best.pt", ck / "val_probs.npy"]
    manifest = (ROOT / "reports/M6_candidates.md").read_text(encoding="utf8")
    block = manifest.split(f"### {key} · ")[1].split("###")[0]
    for path in paths:
        digest = block.split("- " + path.name + " ")[1].split(chr(96))[1]
        verify(path, digest)
    h = json.loads(history.read_text(encoding="utf8"))
    cfg = h["config"]
    require(
        h["classes"] == list(CLASSES)
        and cfg["name"] == name
        and cfg["seed"] == 42
        and cfg["strategy"] == "lora",
        "版本不符",
    )
    rev = DINO if key == "A" else RAD
    snapshot = (
        Path(HF_HUB_CACHE) / ("models--" + cfg["backbone"].replace("/", "--")) / "snapshots" / rev
    )
    require((snapshot / "model.safetensors").is_file(), "離線快照缺失")
    config_digest, weight_digest = {
        DINO: (
            "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
            "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
        ),
        RAD: (
            "89daf9751d9576d586dedf9543c1083211611fa3a36908db7a799b3ce7c68ede",
            "dbfb9f54459c38773505de64a6ab7807bdcb392610fe1e697166342e43fb91ae",
        ),
    }[rev]
    verify(snapshot / "config.json", config_digest)
    verify(snapshot / "model.safetensors", weight_digest)
    return h, ck, snapshot


def model_for(h, ck, snapshot):
    cfg = h["config"]
    model = ChestXrayClassifier(
        AutoModel.from_pretrained(str(snapshot), local_files_only=True, use_safetensors=True)
    )
    configure_strategy(
        model,
        "lora",
        head_lr=cfg["lr"],
        backbone_lr=cfg["backbone_lr"],
        rank=cfg["rank"],
        alpha=cfg["alpha"],
        weight_decay=cfg["weight_decay"],
    )
    restore_trainable(model, torch.load(ck / "best.pt", map_location="cpu", weights_only=True), h)
    (layer,) = [m for n, m in model.named_modules() if n.endswith("layer.11.norm1")]
    return model.cuda(), layer


def predict(key, version, frame, boxes, folder):
    h, ck, snapshot = version
    seed_everything(42)
    model, layer = model_for(h, ck, snapshot)
    size = h["config"]["input_size"]
    data = ChestXrayDataset(frame, build_transform(train=False, size=size, **h["normalization"]))
    folder.mkdir()
    targets = {}
    for image, label in boxes:
        targets.setdefault(image, []).append(CLASSES.index(label))
    keys = frame[IMAGE_COL].tolist()
    start = time.monotonic()
    completed = 0
    # 分開無框與有框影像以限制梯度記憶體。回讀時以影像鍵恢復原序。
    for grad, batch in [(False, h.get("val_batch_size") or h["config"]["batch_size"]), (True, 4)]:
        indexes = [i for i, k in enumerate(keys) if (k in targets) == grad]
        loader = DataLoader(torch.utils.data.Subset(data, indexes), batch_size=batch, num_workers=0)
        for offset, (pixels, _) in enumerate(loader):
            names = [keys[i] for i in indexes[offset * batch : offset * batch + len(pixels)]]
            requests = [(i, c) for i, k in enumerate(names) for c in targets.get(k, [])]
            with torch.set_grad_enabled(grad), torch.autocast("cuda", enabled=h["amp_enabled"]):
                probs, maps = predict_with_maps(model, pixels.cuda(), layer, requests)
            require(set(maps) == set(requests), "熱圖鍵不符")
            require(
                all(v.shape == (size // 14,) * 2 and np.isfinite(v).all() for v in maps.values()),
                "熱圖不符",
            )
            save(
                folder / f"{completed:06}.npz",
                ids=np.array(names),
                probs=probs,
                **{f"map_{i}_{c}": v for (i, c), v in maps.items()},
            )
            completed += len(names)
            if offset % 25 == 0 or completed == len(keys):
                print(key, completed, len(keys), round(time.monotonic() - start, 1), flush=True)
    return read_shards(folder, keys, boxes)


def read_shards(folder, keys, boxes):
    rows = {}
    maps = {}
    for shard in sorted(folder.glob("*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            names = data["ids"].tolist()
            for name, p in zip(names, data["probs"], strict=True):
                require(name not in rows, "重複預測")
                rows[name] = p
            for k in data.files:
                if k.startswith("map_"):
                    _, i, c = k.split("_")
                    maps[names[int(i)], CLASSES[int(c)]] = data[k]
    require(
        len(set(keys)) == len(keys) and set(keys) == set(rows) and set(maps) == set(boxes),
        "影像鍵或框不符",
    )
    p = np.stack([rows[k] for k in keys])
    require(p.shape == (len(keys), len(CLASSES)) and ((p >= 0) & (p <= 1)).all(), "無效機率")
    return p, maps


def labels(frame):
    return frame[list(CLASSES)].to_numpy(dtype=np.int8)


def check_val(p, version, y):
    h, ck, _ = version
    ref = np.load(ck / "val_probs.npy", allow_pickle=False)
    threshold = np.array(h["best_thresholds"]["threshold"])
    require(
        ref.shape == p.shape
        and np.array_equal(validation_thresholds(y, ref)["threshold"], threshold),
        "封存閾值不符",
    )
    change = np.abs(p - ref)
    flips = np.mean((p >= threshold) != (ref >= threshold), axis=0)
    delta = abs(summarize(y, p)["macro_auroc"] - h["best_val_macro_auroc"])
    require(
        change.max() <= 0.005 and flips.max() <= 0.001 and delta <= 0.0001, "val 超過預定浮點容差"
    )
    return {
        "max_error": float(change.max()),
        "max_flip_rate": float(flips.max()),
        "macro_delta": delta,
    }


def view_scores(train, frame):
    return view_baseline(train[VIEW_COL].tolist(), labels(train), frame[VIEW_COL].tolist())


def stats(frame, probs, thresholds, boxes, heat, drains, draws):
    y = labels(frame)
    ids = frame[PATIENT_COL].astype(str).to_numpy()
    names = frame[IMAGE_COL].tolist()
    keep = set(names)
    out = {}
    for view in ("all", "PA", "AP"):
        mask = np.ones(len(y), bool) if view == "all" else (frame[VIEW_COL] == view).to_numpy()
        group = {}
        for code in [*probs, *PAIRS]:
            key = code[0]
            ref = probs[code[1]][mask] if len(code) == 2 else None
            result = group_metrics(
                y[mask],
                probs[key][mask],
                ids[mask].tolist(),
                thresholds[key],
                reference=ref,
                draws=draws,
            )
            group[code] = result if ref is None else result["ranking"]
            print(view, code, flush=True)
        out[view] = group
    pos = y[:, LABEL] == 1
    tubes = [drains.get(name) for name, flag in zip(names, pos, strict=True) if flag]
    out["tube"] = {
        k: tube_recall(
            p[pos, LABEL],
            tubes,
            ids[pos].tolist(),
            threshold=float(thresholds[k][LABEL]),
            draws=draws,
        )
        for k, p in probs.items()
    }
    subset = {k: v for k, v in boxes.items() if k[0] in keep}
    out["localization"] = {
        k: {
            "scores": pointing_game(m, subset),
            "constant": sum(int(np.ptp(m[t]) == 0) for t in subset),
        }
        for k, m in heat.items()
    }
    return out


def metadata(frame, formal):
    names = frame[IMAGE_COL].tolist()
    if not formal:
        # 假框及假胸管僅驗證運算，禁止作為研究結果。
        boxes = {(names[i], CLASSES[i % 14]): [(0, 0, 512, 512)] for i in range(64)}
        boxes[names[0], CLASSES[1]] = [(512, 512, 512, 512)]
        return boxes, {name: i % 2 for i, name in enumerate(names)}, set(names[:12])
    import csv

    boxes = {}
    raw = load_bboxes()
    for name, label, x, y, w, h in raw.itertuples(index=False, name=None):
        boxes.setdefault((name, label), []).append((x, y, w, h))
    images = {k[0] for k in boxes}
    require(
        len(raw) == 984
        and len(images) == 880
        and images <= set(names)
        and raw.label.nunique() == 8,
        "框標註不符",
    )
    tubes = load_drain_annotations()
    require(tubes[IMAGE_COL].is_unique, "胸管重複")
    drains = dict(tubes.itertuples(index=False, name=None))
    flags = [drains.get(k) for k, y in zip(names, labels(frame)[:, LABEL], strict=True) if y]
    require(
        [flags.count(i) for i in (1, 0, None)] == [1021, 739, 905] and len(flags) == 2665,
        "胸管分群不符",
    )
    with (ROOT / "reports/M6_exclusions.csv").open(encoding="utf8") as f:
        excluded = {r["image_id"] for r in csv.DictReader(f)}
    require(len(excluded) == 12 and excluded <= set(names), "清理名單不符")
    require(
        frame[PATIENT_COL].nunique() == 2797
        and frame[VIEW_COL].value_counts().to_dict() == {"PA": 11096, "AP": 14500},
        "群組不符",
    )
    return boxes, drains, excluded


def check_entry(split, folder, val_passed):
    """既有目錄視為可能已有推論，無法確認時不重啟。"""
    require(not folder.exists(), "禁止重啟既有評估")
    if split == "test":
        require(val_passed, "須先通過同版 val")


def managed_process(state, token):
    """Windows venv 啟動器會另開 Python 子程序，jobs.py 持有啟動器 PID。"""
    valid_pids = {os.getpid()}
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        valid_pids.add(os.getppid())
    return (
        state.get("state") == "running"
        and state.get("run") == token
        and state.get("pid") in valid_pids
    )


def main():
    import shutil

    from chestxraylab.cache import CACHE_DIR

    require(os.getenv("AI_FLOW_JOB_RUN") and sys.argv[1:] in (["val"], ["test"]), "限 jobs.py")
    from _flow import load_config
    from jobs import check_training_host, directory, outcome, read

    check_training_host()
    split = sys.argv[1]
    formal = split == "test"
    folder = BASE / split
    # 監控器先啟動子程序再保存 pid，等該批心跳登記完成。
    for _ in range(60):
        state = read(directory(ROOT, "m6_" + split))
        if managed_process(state, os.environ["AI_FLOW_JOB_RUN"]):
            break
        time.sleep(0.25)
    else:
        raise SystemExit("無相符的正式機監控任務")
    check_entry(
        split,
        folder,
        formal and outcome(ROOT, "m6_val", load_config()["jobs"]["m6_val"]) == "通過",
    )
    require(
        torch.cuda.is_available() and shutil.disk_usage(ROOT).free > 3 * 1024**3, "GPU 或空間不足"
    )
    verify(
        ROOT / "data/splits/split_v1.csv",
        "aa84f99e60465f3c38b4d419ddcabd0bb362ea3b170758ff72985e93cb59cdd7",
    )
    verify(
        ROOT / "reports/M6_exclusions.csv",
        "72f13296b81aedb34d6a4d394edef204ede8ea694d3104b08529091ec13921f8",
    )
    versions = {key: inputs(key) for key in VERSIONS}
    train = load_split_frame("train")
    val = load_split_frame("val")
    frame = load_split_frame(split) if formal else val
    require(len(frame) == (25596 if formal else 8783) and frame[IMAGE_COL].is_unique, "樣本數不符")
    require(all((CACHE_DIR / k).is_file() for k in frame[IMAGE_COL]), "快取不全")
    boxes, drains, excluded = metadata(frame, formal)
    keep = ~frame[IMAGE_COL].isin(excluded).to_numpy()
    thresholds = {
        k: np.array(h["best_thresholds"]["threshold"]) for k, (h, _, _) in versions.items()
    }
    thresholds["V"] = np.array(
        validation_thresholds(labels(val), view_scores(train, val))["threshold"]
    )
    probs = {"V": view_scores(train, frame)}
    heat = {}
    result = {
        "split": split,
        "warning": WARNING,
        "classes": list(CLASSES),
        "validation": {},
        "thresholds": {k: v.tolist() for k, v in thresholds.items()},
    }
    folder.mkdir(parents=True, exist_ok=False)
    print(WARNING, split, flush=True)
    save(folder / "view.npz", ids=frame[IMAGE_COL].to_numpy(dtype=str), probs=probs["V"])
    for k, version in versions.items():
        probs[k], heat[k] = predict(k, version, frame, boxes, folder / k)
        if not formal:
            result["validation"][k] = check_val(probs[k], version, labels(frame))
            print(k, result["validation"][k], flush=True)
        torch.cuda.empty_cache()
    for name, mask in [("original", np.ones(len(frame), bool)), ("clean", keep)]:
        result[name] = stats(
            frame.loc[mask],
            {k: p[mask] for k, p in probs.items()},
            thresholds,
            boxes,
            heat,
            drains,
            2000 if formal else 3,
        )
        write_json(folder / (name + ".json"), result[name])
    write_json(folder / "summary.json", result)


if __name__ == "__main__":
    main()
