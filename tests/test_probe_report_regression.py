"""T01 鎖後獨立回歸。僅使用合成資料，不動驗收標籤。"""

import json
import re
import struct
import zlib

import pytest
from PIL import Image

from chestxraylab.probe_report import write_report


@pytest.fixture
def report(tmp_path):
    data = {
        "config": {"backbone": "lab/probe", "seed": 42, "limit": None},
        "strategy": "linear_probe",
        "trainable_parameters": 10,
        "total_parameters": 1000,
        "train_images": 77706,
        "val_images": 8783,
        "best_epoch": 1,
        "best_val_macro_auroc": 0.7,
        "history": [
            dict(
                epoch=1,
                train_loss=0.2,
                val_loss=0.3,
                val_macro_auroc=0.7,
                epoch_seconds=4,
                gpu_peak_gb=2.1,
            )
        ],
    }
    Image.new("L", (2, 2)).save(tmp_path / "curves.png")
    output = tmp_path / "summary.md"
    output.write_bytes(b"original")
    return data, output


def test_missing_epoch_metric_is_not_the_best_score(tmp_path, report):
    data, output = report
    del data["history"][0]["val_macro_auroc"]
    (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\bval_macro_auroc\b") as error:
        write_report(tmp_path, output)
    assert "best_val_macro_auroc" not in str(error.value)
    assert output.read_bytes() == b"original"


def test_curve_needs_pixel_decode(tmp_path, report):
    data, output = report
    (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
    curve = tmp_path / "curves.png"
    raw = bytearray(curve.read_bytes())
    pos = raw.index(b"IDAT")
    end = pos + 4 + struct.unpack(">I", raw[pos - 4 : pos])[0]
    raw[pos + 4] = 0  # 破壞 zlib 標頭，再修復區塊 CRC，讓結構檢查仍能通過。
    raw[end : end + 4] = struct.pack(">I", zlib.crc32(raw[pos:end]))
    curve.write_bytes(raw)
    with Image.open(curve) as image:
        image.verify()
    with Image.open(curve) as image, pytest.raises(OSError):
        image.load()
    with pytest.raises(ValueError, match=r"(?i)png|曲線|curve"):
        write_report(tmp_path, output)
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("field", ["val_macro_auroc", "epoch"])
@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), float("-inf")])
def test_epoch_field_boundary(tmp_path, report, index, field, invalid):
    """逐輪的欄位名必須獨立可辨，不能用 best_ 欄位的子字串矇混。"""
    data, output = report
    data["history"] = [dict(data["history"][0], epoch=n) for n in (1, 2, 3)]
    row = data["history"][index]
    if invalid is None:
        del row[field]
    else:
        row[field] = invalid
    (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"\b{field}\b") as error:
        write_report(tmp_path, output)
    assert f"best_{field}" not in str(error.value)
    assert output.read_bytes() == b"original"


def test_only_the_bad_field_is_reported(tmp_path, report):
    """單獨破壞每個必要欄位，逐次比對實際指出的欄位集合。"""
    from copy import deepcopy

    original, output = report
    fields = set(original) | set(original["config"]) | set(original["history"][0])
    for section, record in (
        ("root", original),
        ("config", original["config"]),
        ("history", original["history"][0]),
    ):
        for field, value in record.items():
            variants = ["missing"]
            if type(value) in (int, float):
                variants.extend([float("nan"), float("inf"), float("-inf")])
            for variant in variants:
                data = deepcopy(original)
                target = {"root": data, "config": data["config"], "history": data["history"][0]}[
                    section
                ]
                if variant == "missing":
                    del target[field]
                else:
                    target[field] = variant
                (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
                with pytest.raises(ValueError) as error:
                    write_report(tmp_path, output)
                # 容許 history[0] 或 config 作為欄位路徑前綴。
                text = re.sub(r"^(?:history\[\d+\]|config)[. ]+", "", str(error.value))
                reported = fields.intersection(re.findall(r"[a-z_]+", text.lower()))
                assert reported == {field}, (section, field, variant, text)
                assert output.read_bytes() == b"original"


def test_single_run_violation_has_one_reason(tmp_path, report):
    """對照正式條件的單一違規，以及固定訊息表中的額外值。"""
    from copy import deepcopy

    original, output = report
    original["history"] = [
        dict(original["history"][0], epoch=1, val_macro_auroc=0.65),
        dict(original["history"][0], epoch=2, val_macro_auroc=0.71),
    ]
    original.update(best_epoch=2, best_val_macro_auroc=0.71)
    checks = [
        ("seed", [41, 43], "seed 必須為 42"),
        ("limit", [0, -1, 100, 77706, 77707], "limit 必須為 null"),
        ("train_images", [77705, 77707], "train_images 必須為 77706"),
        ("val_images", [8782, 8784], "val_images 必須為 8783"),
        ("strategy", ["full_finetune", "full", "lora", "unknown"], "strategy 必須為 linear_probe"),
        (
            "backbone",
            [
                "",
                "[x](url)",
                "model\n官方測試集 0.88",
                "__resnet50__",
                "_resnet50_",
                "résnet50",
                "resnet@50",
                "resnet50\n",
            ],
            "backbone 格式錯誤",
        ),
        ("history", [[]], None),
        ("best_epoch", [0, 1, 3], "best_epoch 必須為首次最高分輪次"),
        (
            "best_val_macro_auroc",
            [0.65, 0.72, 0.7100000001, 0.7099999999],
            "best_val_macro_auroc 必須等於最高分",
        ),
    ]
    for field, values, expected in checks:
        for value in values:
            data = deepcopy(original)
            target = data["config"] if field in data["config"] else data
            target[field] = value
            (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
            with pytest.raises(ValueError) as error:
                write_report(tmp_path, output)
            message = str(error.value).lower()
            if expected is not None:
                assert message == expected.lower(), (field, value)
            else:
                assert re.search(r"history|紀錄|記錄|輪次", message)
                assert re.search(r"空|empty|至少一|沒有紀錄|no records", message)
                _exclude_other_fields(message, original, {"history"})
            assert output.read_bytes() == b"original"


def _exclude_other_fields(message, data, allowed):
    fields = set(data) | set(data["config"]) | set(data["history"][0])
    assert not (fields - allowed).intersection(re.findall(r"[a-z_]+", message))
    assert not re.search(r"訓練影像|驗證影像|種子|骨幹|策略|最佳輪|最佳分數|損失|參數量", message)


def test_curve_errors_do_not_blame_run_fields(tmp_path, report):
    data, output = report
    (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
    curve = tmp_path / "curves.png"
    valid = curve.read_bytes()
    curve.unlink()
    for content in [None, b"", b"not an image", valid[:42], b"GIF89a"]:
        if content is not None:
            curve.write_bytes(content)
        with pytest.raises(ValueError) as error:
            write_report(tmp_path, output)
        message = str(error.value).lower()
        assert re.search(r"曲線|curve|png|圖檔", message)
        reason = (
            r"缺|不存在|找不到|missing|not found"
            if content is None
            else (r"解碼|損壞|無效|無法|格式|不是|不完整|invalid|decode|corrupt|truncated")
        )
        assert re.search(reason, message)
        _exclude_other_fields(message, data, set())
        assert output.read_bytes() == b"original"


def test_tie_only_invalidates_epoch(tmp_path, report):
    data, output = report
    data["history"] = [
        dict(data["history"][0], epoch=n, val_macro_auroc=0.71) for n in (1, 2)
    ]
    data.update(best_epoch=2, best_val_macro_auroc=0.71)
    (tmp_path / "history.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        write_report(tmp_path, output)
    assert str(error.value).lower() == "best_epoch 必須為首次最高分輪次"
    assert output.read_bytes() == b"original"
