from numbers import Integral

import torch


@torch.inference_mode()
def predict_variants(model, images, transform, *, split, class_index):
    """用固定模型逐張推論 T17 配對影像，依原順序回傳指定類別的機率。"""
    if split not in ("train", "val") or model.training:
        raise ValueError("干預推論只允許 train、val 與 eval 模式的模型")
    if isinstance(class_index, bool) or not isinstance(class_index, Integral) or class_index < 0:
        raise ValueError("class_index 必須是非負整數")
    index = int(class_index)

    def predict(image):
        batch = transform(image.copy()).unsqueeze(0)
        logits = model(batch)
        if logits.ndim != 2 or logits.shape[0] != 1 or index >= logits.shape[1]:
            raise ValueError("模型須回傳含指定類別的單張影像 logits")
        if not torch.isfinite(logits).all():
            raise ValueError("模型輸出的所有 logits 都必須是有限值")
        return logits[0, index].float().sigmoid().item()

    return {
        key: predict(value) if key == "original" else [predict(image) for image in value]
        for key, value in images.items()
    }
