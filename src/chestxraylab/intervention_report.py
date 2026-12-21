_DISCLOSURE = "RAD-DINO 預訓練看過全部 NIH 影像（含 val 與 test）。"
_METHODS = ("median", "linear")


def _interpret(low: float, high: float) -> str:
    if low > 0:
        return "支持額外依賴"
    if high < 0:
        return "反向差異"
    return "證據不足"


def _decimal(value: float | None) -> str:
    return "無法估計" if value is None else f"{value:.4f}"


def render(effects, localization, *, split, patients, images) -> str:
    """將主模型 B 的干預效果與定位彙總排成 Markdown。

    呼叫端須先核對兩份彙總的模型、切分、影像清單與正式樣本數。

    Raises:
        ValueError: 切分不合法，或病人與影像計數不符合要求。
    """
    if not isinstance(split, str) or split not in ("train", "val"):
        raise ValueError("切分只接受 train 或 val")
    if type(patients) is not int or type(images) is not int or not 0 < patients <= images:
        raise ValueError("病人數與影像數須為正整數，且病人數不得超過影像數")

    lines = [
        "# 主模型 B（RAD-DINO 518）胸管遮蔽研究",
        "",
        f"切分 {split}，共 {patients} 位病人、{images} 張影像。",
        "",
        "## 配對效果",
        "",
        "matched 的正差代表匹配對照分數高於遮管分數。"
        "drop 與 random 分別以原圖分數及隨機對照平均分數減去遮管分數。"
        "flip 是固定閾值下由陽性轉為陰性的比例。",
        "",
        "各病人等權。low 與 high 為病人配對重抽的 95% 區間上下界，valid 為有效重抽次數。",
        "",
        _DISCLOSURE,
        "",
        "| method | metric | estimate | low | high | valid |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for method in _METHODS:
        for metric in ("drop", "matched", "random", "flip"):
            row = effects[method][metric]
            lines.append(
                f"| {method} | {metric} | {row['estimate']:.4f} | "
                f"{row['low']:.4f} | {row['high']:.4f} | {row['valid']:d} |"
            )

    for method in _METHODS:
        matched = effects[method]["matched"]
        label = _interpret(matched["low"], matched["high"])
        lines.extend(["", f"{method} matched：{label}"])
    median = effects["median"]["matched"]["estimate"]
    linear = effects["linear"]["matched"]["estimate"]
    if median < 0 < linear or linear < 0 < median:
        lines.extend(["", "填補方向不穩定"])

    return "\n".join(
        [
            *lines,
            "",
            "## 胸管熱圖定位",
            "",
            "前三欄依序為命中率、平均能量占比與平均富集度。"
            "valid 為有效熱圖數，zero_maps 為全零熱圖數。",
            "",
            _DISCLOSURE,
            "",
            "| hit_rate | mean_energy | mean_enrichment | valid | zero_maps |",
            "| ---: | ---: | ---: | ---: | ---: |",
            f"| {_decimal(localization['hit_rate'])} | {_decimal(localization['mean_energy'])} | "
            f"{_decimal(localization['mean_enrichment'])} | {localization['valid']:d} | "
            f"{localization['zero_maps']:d} |",
            "",
            "## 研究限制",
            "",
            "本研究屬探索性分析，非醫療用途。胸管與病灶共定位及修補痕跡都可能影響模型分數，"
            "不能據此判定因果關係。",
            "",
            "病例選擇與時間變化可能影響結果，缺乏外部驗證，不能推論泛化能力或偽陽性率。",
            "",
        ]
    )
