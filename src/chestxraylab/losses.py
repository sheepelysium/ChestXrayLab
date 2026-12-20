import torch


def build_loss(train_targets: torch.Tensor, *, weighted: bool) -> torch.nn.BCEWithLogitsLoss:
    """依訓練標籤建立多標籤平均 BCE，可選用逐類正樣本權重。"""
    if not isinstance(weighted, bool):
        raise ValueError("weighted 必須是布林值")
    if not isinstance(train_targets, torch.Tensor):
        raise ValueError("train_targets 必須是 PyTorch 張量")
    if train_targets.ndim != 2 or train_targets.numel() == 0:
        raise ValueError("train_targets 必須是非空的二維矩陣")

    positive = train_targets == 1
    if not (positive | (train_targets == 0)).all():
        raise ValueError("訓練標籤只能是 0 或 1")
    if not weighted:
        return torch.nn.BCEWithLogitsLoss(reduction="mean")

    positives = positive.sum(dim=0)
    negatives = train_targets.shape[0] - positives
    if ((positives == 0) | (negatives == 0)).any():
        raise ValueError("加權時每一欄都必須同時有陽性和陰性樣本")

    # 極小權重在 BCE 內部與 1 相減時容易損失精度。
    pos_weight = negatives.double() / positives
    return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")
