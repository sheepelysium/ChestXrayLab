"""M2：訓練 linear probe（骨幹凍結，只訓練分類頭），只用 train 與 val。

只在正式機取得當次授權後經 scripts/jobs.py 啟動。
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    """解析參數並開始訓練。"""
    from jobs import check_training_host

    check_training_host()
    if not os.environ.get("AI_FLOW_JOB_RUN"):
        raise SystemExit("請由正式機的 scripts/jobs.py 管理訓練")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("正式訓練需要 CUDA")
    # 在這裡才匯入：Windows 的 DataLoader 子行程會重新匯入主程式，
    # 放在檔案開頭的話每個子行程都要多載入一次 transformers，啟動會慢很多。
    from chestxraylab.train import TrainConfig, fit

    defaults = TrainConfig(name="linear_probe")
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--name", default=defaults.name)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--max-epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    result = fit(
        TrainConfig(
            name=args.name,
            batch_size=args.batch_size,
            lr=args.lr,
            max_epochs=args.max_epochs,
            patience=args.patience,
            workers=args.workers,
            limit=args.limit,
        )
    )
    print(
        f"最佳 epoch {result['best_epoch']}，val macro AUROC {result['best_val_macro_auroc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
