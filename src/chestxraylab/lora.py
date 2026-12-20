"""DINOv2 分類器的微調策略。"""

from math import isfinite
from numbers import Real

from peft import LoraConfig, inject_adapter_in_model
from torch import nn
from torch.optim import AdamW

from chestxraylab.models import ChestXrayClassifier


def _projection_paths(backbone: nn.Module) -> list[str]:
    """掛載前逐層檢查，避免只替部分注意力投影加上 LoRA。"""
    layers = getattr(getattr(backbone, "encoder", None), "layer", None)
    if not layers or len(layers) != backbone.config.num_hidden_layers:
        raise ValueError("DINOv2 編碼器層數不符")

    paths = []
    for index, layer in enumerate(layers):
        attention = getattr(layer, "attention", None)
        for name in ("q_proj", "v_proj"):
            path = f"encoder.layer.{index}.attention.{name}"
            if not isinstance(getattr(attention, name, None), nn.Linear):
                raise ValueError(f"缺少線性投影 {path}")
            paths.append(path)
    return paths


def validate_strategy(
    strategy: str,
    *,
    head_lr: float,
    backbone_lr: float,
    rank: int = 8,
    alpha: int = 16,
) -> None:
    """在載入模型前檢查各策略共用的參數限制。"""
    if not isinstance(strategy, str) or strategy not in ("linear_probe", "full", "lora"):
        raise ValueError("未知的微調策略")
    for rate in (head_lr, backbone_lr):
        if isinstance(rate, bool) or not isinstance(rate, Real) or not isfinite(rate):
            raise ValueError("學習率須為有限實數")
    if not 0 < backbone_lr < head_lr:
        raise ValueError("學習率須符合 0 < backbone_lr < head_lr")
    for value in (rank, alpha):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("rank 和 alpha 須為正整數")


def configure_strategy(
    model: ChestXrayClassifier,
    strategy: str,
    *,
    head_lr: float,
    backbone_lr: float,
    rank: int = 8,
    alpha: int = 16,
    weight_decay: float = 0.0,
) -> AdamW:
    """原地設定新建分類器的微調策略，回傳僅含可訓練參數的 AdamW。"""
    validate_strategy(strategy, head_lr=head_lr, backbone_lr=backbone_lr, rank=rank, alpha=alpha)
    if strategy == "linear_probe":
        model.freeze_backbone()
    elif strategy == "full":
        model.requires_grad_(True)
        return AdamW(
            [
                {"params": model.backbone.parameters(), "lr": backbone_lr},
                {"params": model.head.parameters(), "lr": head_lr},
            ],
            weight_decay=weight_decay,
        )
    else:
        config = LoraConfig(
            r=rank, lora_alpha=alpha, target_modules=_projection_paths(model.backbone)
        )
        # PEFT 凍結原始權重，保留骨幹計算圖供 A/B 反向傳播。
        inject_adapter_in_model(config, model.backbone)
        model.backbone.train(model.training)

    model.head.requires_grad_(True)
    return AdamW(model.trainable_parameters(), lr=head_lr, weight_decay=weight_decay)
