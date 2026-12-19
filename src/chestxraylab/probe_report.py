import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

_METRICS = ("train_loss", "val_loss", "val_macro_auroc", "epoch_seconds", "gpu_peak_gb")


def _required(record: dict, key: str):
    if key not in record:
        raise ValueError(f"缺少必要欄位 {key}")
    return record[key]


def _number(record: dict, key: str, *, integer: bool = False) -> int | float:
    value = _required(record, key)
    if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{key} 必須為有限數字")
    if integer and not isinstance(value, int):
        raise ValueError(f"{key} 必須為整數")
    return value


def _validate(data: dict) -> None:
    if not isinstance(data, dict):
        raise ValueError("history.json 必須為物件")
    config = _required(data, "config")
    if not isinstance(config, dict):
        raise ValueError("config 必須為物件")
    name = _required(config, "backbone")
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z0-9_./-]+", name)
        or (name.startswith("_") and name.endswith("_"))
    ):
        raise ValueError("backbone 格式錯誤")
    if _required(data, "strategy") != "linear_probe":
        raise ValueError("strategy 必須為 linear_probe")
    if _number(config, "seed", integer=True) != 42:
        raise ValueError("seed 必須為 42")
    if _required(config, "limit") is not None:
        raise ValueError("limit 必須為 null")
    for field, count in (("train_images", 77706), ("val_images", 8783)):
        if _number(data, field, integer=True) != count:
            raise ValueError(f"{field} 必須為 {count}")
    for field in ("trainable_parameters", "total_parameters", "best_epoch"):
        _number(data, field, integer=True)
    _number(data, "best_val_macro_auroc")

    history = _required(data, "history")
    if not isinstance(history, list) or not history:
        raise ValueError("history 必須為非空陣列")
    for index, row in enumerate(history):
        if not isinstance(row, dict):
            raise ValueError(f"history[{index}] 必須為物件")
        try:
            _number(row, "epoch", integer=True)
            for field in _METRICS:
                _number(row, field)
        except ValueError as exc:
            raise ValueError(f"history[{index}] {exc}") from exc

    # max 在同分時保留第一筆，直接比對原始分數與該筆記載的輪次。
    best = max(history, key=lambda row: row["val_macro_auroc"])
    if data["best_val_macro_auroc"] != best["val_macro_auroc"]:
        raise ValueError("best_val_macro_auroc 必須等於最高分")
    if data["best_epoch"] != best["epoch"]:
        raise ValueError("best_epoch 必須為首次最高分輪次")


def _check_curve(path: Path) -> None:
    try:
        with Image.open(path, formats=["PNG"]) as image:
            image.verify()
        with Image.open(path, formats=["PNG"]) as image:
            image.load()
    except FileNotFoundError as exc:
        raise ValueError("缺少訓練曲線 curves.png") from exc
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("curves.png 無法完整解碼為 PNG") from exc


def _markdown(data: dict, curve: str) -> str:
    config = data["config"]
    lines = [
        "# M2 Linear Probe",
        "",
        "非醫療用途",
        "",
        f"- 模型：{config['backbone']}",
        "- 策略：Linear Probe（凍結骨幹）",
        f"- 種子：{config['seed']}",
        f"- 可訓練參數：{data['trainable_parameters']}",
        f"- 總參數：{data['total_parameters']}",
        f"- 訓練影像：{data['train_images']}",
        f"- 驗證影像：{data['val_images']}",
        f"- 最佳 epoch：{data['best_epoch']}",
        f"- 最佳 val macro AUROC：{data['best_val_macro_auroc']:.6f}",
        "",
        "| Epoch | Train loss | Val loss | Val macro AUROC | 耗時（含驗證，秒） | "
        "GPU 記憶體峰值（GiB） |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["history"]:
        metrics = " | ".join(f"{row[key]:.6f}" for key in _METRICS)
        lines.append(f"| {row['epoch']} | {metrics} |")
    lines.extend(["", f"![訓練曲線]({curve})", ""])
    return "\n".join(lines)


def write_report(run_dir: Path, output: Path) -> None:
    """從正式 Linear Probe 執行紀錄產生 Markdown 報告。"""
    try:
        data = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"無法讀取 history.json：{exc}") from exc
    _validate(data)
    curve = run_dir / "curves.png"
    _check_curve(curve)
    report = _markdown(data, Path(os.path.relpath(curve, output.parent)).as_posix())

    # 在同一目錄完成寫入並關檔後才替換舊報告。
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(report, encoding="utf-8", newline="\n")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
