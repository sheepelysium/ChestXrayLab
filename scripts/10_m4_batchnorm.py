"""以固定訓練影像比較 ResNet-50 的 BatchNorm 統計，僅 CPU 前向。"""

import json
import os
from pathlib import Path


def main():
    if not os.environ.get("AI_FLOW_JOB_RUN"):
        raise SystemExit("請由 scripts/jobs.py 管理")
    from jobs import check_training_host

    check_training_host()
    import numpy as np
    import torch
    from torchvision.models import resnet50

    from chestxraylab.bn_study import compare_batches
    from chestxraylab.dataset import ChestXrayDataset, load_split_frame
    from chestxraylab.transforms import build_transform

    out = Path("reports/runs/m4_bn/stats.json")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    frame = load_split_frame("train")
    indices = np.random.default_rng(42).choice(len(frame), size=32, replace=False)
    transform = build_transform(
        train=False, size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    data = ChestXrayDataset(frame.iloc[indices], transform)
    images = torch.stack([data[i][0] for i in range(32)])
    stats = compare_batches(resnet50(weights=None), images)
    if len(stats) != 53 or any(
        s["updates_2"] != 16 or s["updates_32"] != 1 for s in stats.values()
    ):
        raise ValueError("BatchNorm 層數或更新次數不符")
    text = json.dumps(stats, allow_nan=False, indent=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as stream:
        stream.write(text)
    print(f"完成 {len(stats)} 層對照")


if __name__ == "__main__":
    main()
