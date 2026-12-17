"""模型：預訓練的 ViT 骨幹加上一層線性分類頭。"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoImageProcessor, AutoModel

from chestxraylab.data import CLASSES

DINOV2 = "facebook/dinov2-base"


class ChestXrayClassifier(nn.Module):
    """骨幹取出整張圖的特徵向量（CLS token），分類頭把它轉成 14 類的 logit。

    Args:
        backbone: 輸出含 ``pooler_output``、且 ``config.hidden_size`` 為特徵維度的模型。
        num_classes: 類別數。
    """

    def __init__(self, backbone: nn.Module, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_size, num_classes)
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        """凍結骨幹：參數不再更新，並固定在 eval 模式（linear probe 用）。"""
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.backbone_frozen = True

    def train(self, mode: bool = True) -> ChestXrayClassifier:
        """切換訓練／評估模式；骨幹凍結時一律留在 eval 模式。"""
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        return self

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """回傳 ``(batch, num_classes)`` 的 logit（還沒過 sigmoid）。"""
        if self.backbone_frozen:
            # 凍結時不需要骨幹的梯度，不建計算圖可以省下大部分記憶體。
            with torch.no_grad():
                features = self.backbone(pixel_values=pixel_values).pooler_output
        else:
            features = self.backbone(pixel_values=pixel_values).pooler_output
        return self.head(features)

    def trainable_parameters(self) -> list[nn.Parameter]:
        """回傳會被更新的參數。"""
        return [p for p in self.parameters() if p.requires_grad]


def load_normalization(name: str = DINOV2) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """從預訓練模型的前處理設定檔讀取正規化的平均值與標準差。"""
    processor = AutoImageProcessor.from_pretrained(name)
    return tuple(processor.image_mean), tuple(processor.image_std)


def build_linear_probe(name: str = DINOV2) -> ChestXrayClassifier:
    """建立 linear probe 用的模型：骨幹凍結，只訓練分類頭。"""
    model = ChestXrayClassifier(AutoModel.from_pretrained(name))
    model.freeze_backbone()
    return model
