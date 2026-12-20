"""依訓練紀錄還原部分權重。"""

import torch
from torch import nn


def _matches_config(value: object, expected: object) -> bool:
    """依紀錄的 JSON 結構比對，避免非原生值覆寫相等運算。"""
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and len(value) == len(expected)
            and all(
                type(key) is str and key in expected and _matches_config(item, expected[key])
                for key, item in value.items()
            )
        )
    if isinstance(expected, list):
        return (
            isinstance(value, list)
            and len(value) == len(expected)
            and all(_matches_config(a, b) for a, b in zip(value, expected, strict=True))
        )
    return type(value) in (str, int, float, bool, type(None)) and value == expected


@torch.no_grad()
def restore_trainable(model: nn.Module, checkpoint: dict, history: dict) -> nn.Module:
    """核對完整份 checkpoint 後，原地還原可訓練參數並回傳評估模式的模型。

    Raises:
        ValueError: 訓練紀錄不符、參數名稱不完整或張量不合規。
    """
    classes = checkpoint.get("classes")
    if not isinstance(classes, (list, tuple)) or list(classes) != history["classes"]:
        raise ValueError("checkpoint 的類別或順序與訓練紀錄不符")
    config = checkpoint.get("config")
    if not _matches_config(config, history["config"]):
        raise ValueError("checkpoint 的設定與訓練紀錄不符")
    epoch = checkpoint.get("epoch")
    if type(epoch) is not int or epoch != history["best_epoch"]:
        raise ValueError("checkpoint 的輪次與最佳輪次不符")

    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    state = checkpoint.get("state")
    if not isinstance(state, dict) or state.keys() != trainable.keys():
        raise ValueError("checkpoint 的 state 必須恰好包含所有可訓練參數")

    for name, parameter in trainable.items():
        value = state[name]
        if (
            type(value) is not torch.Tensor
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_nested
            or value.dtype != torch.float32
            or value.shape != parameter.shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"checkpoint 的參數張量不合規：{name}")

    for name, parameter in trainable.items():
        parameter.copy_(state[name])
    model.eval()
    return model
