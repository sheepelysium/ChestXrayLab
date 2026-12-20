"""訓練迴圈：混合精度、每個 epoch 在 val 上評估、早停、存最佳權重、畫曲線。

只讀 train 與 val；test 在 M6 之前不會被載入（規格第 8 節第 2 條）。
每一步的參數更新交給 ``chestxraylab.train_step.train_step``。
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel

from chestxraylab.data import CLASSES, PROJECT_ROOT, REPORTS_DIR, SEED
from chestxraylab.dataset import TUNING_SPLITS, ChestXrayDataset, load_split_frame
from chestxraylab.evaluation import summarize, validation_thresholds
from chestxraylab.lora import configure_strategy, validate_strategy
from chestxraylab.losses import build_loss
from chestxraylab.models import DINOV2, ChestXrayClassifier, build_linear_probe, load_normalization
from chestxraylab.train_step import train_step, validate_micro_batch_size
from chestxraylab.transforms import INPUT_SIZE, build_transform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RUNS_DIR = REPORTS_DIR / "runs"
RAD_DINO = "microsoft/rad-dino"


@dataclass(frozen=True)
class TrainConfig:
    """一次訓練的全部設定；會原樣寫進紀錄檔。

    Attributes:
        name: 這次訓練的名稱，決定輸出目錄。
        backbone: 預訓練權重的名稱。
        input_size: 輸入邊長。
        batch_size: 每個 batch 的影像數。
        lr: 學習率的最大值（之後以 cosine 降到 0）。
        weight_decay: AdamW 的權重衰減。
        max_epochs: 最多訓練幾個 epoch。
        patience: val macro AUROC 連續幾個 epoch 沒有進步就停止。
        workers: 讀資料的子行程數。
        use_amp: 是否使用混合精度（只在 GPU 上有效）。
        seed: 隨機種子。
        limit: 只取每組的前幾張影像（測試流程用）；``None`` 表示用全部。
        strategy: linear_probe、full 或 lora。
        weighted: 是否依 train 的陰陽性比例加權。
        backbone_lr: 全量微調時的骨幹學習率。
        rank: LoRA 低秩矩陣的秩。
        alpha: LoRA 縮放參數。
    """

    name: str
    backbone: str = DINOV2
    input_size: int = INPUT_SIZE
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    max_epochs: int = 15
    patience: int = 3
    workers: int = 8
    use_amp: bool = True
    seed: int = SEED
    limit: int | None = None
    strategy: str = "linear_probe"
    weighted: bool = False
    backbone_lr: float = 1e-4
    rank: int = 8
    alpha: int = 16


def prepare_experiment(
    config: TrainConfig, model: ChestXrayClassifier, train_targets: torch.Tensor
) -> tuple[nn.BCEWithLogitsLoss, torch.optim.AdamW]:
    """用訓練標籤建立 BCE，並為新建的分類器設定微調策略。"""
    criterion = build_loss(train_targets, weighted=config.weighted)
    if train_targets.is_floating_point():
        criterion.to(dtype=train_targets.dtype)
    optimizer = configure_strategy(
        model,
        config.strategy,
        head_lr=config.lr,
        backbone_lr=config.backbone_lr,
        rank=config.rank,
        alpha=config.alpha,
        weight_decay=config.weight_decay,
    )
    return criterion, optimizer


class EarlyStopping:
    """追蹤目前最好的分數，連續 ``patience`` 次沒有進步就該停。

    Args:
        patience: 容許連續幾次沒有進步。
    """

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best = float("-inf")
        self.best_epoch = 0
        self._bad_epochs = 0

    def update(self, score: float, epoch: int) -> bool:
        """登記一個 epoch 的分數；回傳這次是否刷新了最佳分數。"""
        if score > self.best:
            self.best, self.best_epoch, self._bad_epochs = score, epoch, 0
            return True
        self._bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        """是否已經連續 ``patience`` 次沒有進步。"""
        return self._bad_epochs >= self.patience


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 與 PyTorch 的隨機種子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader_options(val_batch_size: int | None, prefetch_factor: int | None) -> dict[str, int]:
    """檢查批量與預取設定，只回傳明確指定的選項。"""
    options = {}
    for name, value in (("val_batch_size", val_batch_size), ("prefetch_factor", prefetch_factor)):
        if value is None:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必須是正整數")
        options[name] = value
    return options


def make_loader(
    split: str,
    config: TrainConfig,
    mean,
    std,
    *,
    val_batch_size: int | None = None,
    prefetch_factor: int | None = None,
) -> DataLoader:
    """建立訓練或驗證 loader，僅驗證可另設批量，僅多行程可指定預取量。"""
    _loader_options(val_batch_size, prefetch_factor)
    if split not in TUNING_SPLITS:
        raise ValueError("訓練流程只允許 train 或 val")
    frame = load_split_frame(split)
    if config.limit is not None:
        frame = frame.head(config.limit)
    train = split == "train"
    dataset = ChestXrayDataset(
        frame, build_transform(train=train, mean=mean, std=std, size=config.input_size)
    )
    prefetch = {}
    if config.workers > 0 and prefetch_factor is not None:
        prefetch["prefetch_factor"] = prefetch_factor
    return DataLoader(
        dataset,
        batch_size=config.batch_size if train or val_batch_size is None else val_batch_size,
        shuffle=train,
        drop_last=False,
        num_workers=config.workers,
        pin_memory=True,
        persistent_workers=config.workers > 0,
        generator=torch.Generator().manual_seed(config.seed),
        **prefetch,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """在一組資料上跑過一遍，不更新參數。

    Returns:
        ``(平均 loss, 機率, 標籤)``；機率與標籤的形狀為 ``(N, 類別數)``，順序與資料集相同。
    """
    model.eval()
    total_loss, count = 0.0, 0
    probs, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        total_loss += loss.item() * len(images)
        count += len(images)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(targets.cpu().numpy())
    return total_loss / count, np.concatenate(probs), np.concatenate(labels)


def plot_curves(history: list[dict], out: Path) -> None:
    """把每個 epoch 的 loss 與 val macro AUROC 畫成一張圖。"""
    epochs = [h["epoch"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    left.plot(epochs, [h["val_loss"] for h in history], marker="o", label="val")
    left.set_xlabel("epoch")
    left.set_ylabel("BCE loss")
    left.legend()
    right.plot(epochs, [h["val_macro_auroc"] for h in history], marker="o", color="tab:green")
    right.set_xlabel("epoch")
    right.set_ylabel("val macro AUROC")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fit(
    config: TrainConfig,
    *,
    micro_batch_size: int | None = None,
    val_batch_size: int | None = None,
    prefetch_factor: int | None = None,
) -> dict:
    """依指定策略微調分類器，回傳整次訓練的紀錄。

    輸出：

    * ``checkpoints/<name>/best.pt``：val macro AUROC 最高那個 epoch 的可訓練參數
    * ``checkpoints/<name>/val_probs.npy``：同一個 epoch 在 val 上的預測機率
    * ``reports/runs/<name>/history.json``、``curves.png``：設定、每個 epoch 的紀錄與曲線

    Args:
        config: 訓練設定。
        micro_batch_size: 訓練時每段的影像數上限，預設整批計算。
        val_batch_size: 驗證批量，預設沿用訓練批量。
        prefetch_factor: 每個資料載入子行程預取的批次數，預設沿用 PyTorch 設定。

    Returns:
        寫進 ``history.json`` 的內容。
    """
    validate_micro_batch_size(micro_batch_size)
    loader_options = _loader_options(val_batch_size, prefetch_factor)
    validate_strategy(
        config.strategy,
        head_lr=config.lr,
        backbone_lr=config.backbone_lr,
        rank=config.rank,
        alpha=config.alpha,
    )
    if config.backbone not in (DINOV2, RAD_DINO):
        raise ValueError("不支援的預訓練權重")
    if not isinstance(config.weighted, bool):
        raise ValueError("weighted 必須是布林值")
    if not math.isfinite(config.weight_decay) or config.weight_decay < 0:
        raise ValueError("weight_decay 必須是非負有限數")
    if config.seed != SEED:
        raise ValueError("實驗種子須固定為 42")
    if not config.name or Path(config.name).name != config.name or config.name == "..":
        raise ValueError("無效的實驗名稱")
    # Windows 路徑可因大小寫或尾端空格、句點而指向同一目錄。
    name_key = config.name.rstrip(" .").casefold()
    if name_key in ("linear_probe", "weighted_probe"):
        if loader_options:
            raise ValueError("指定驗證批量或預取量須使用獨立的實驗名稱")
        if micro_batch_size is not None:
            raise ValueError("分段訓練須使用獨立的實驗名稱")
        if config != TrainConfig(name_key, weighted=name_key == "weighted_probe"):
            raise ValueError("變更正式實驗設定須使用獨立名稱")
    if config.limit is not None and config.limit <= 0:
        raise ValueError("限制樣本的試跑須使用正整數與獨立的實驗名稱")
    if min(config.batch_size, config.max_epochs, config.patience) < 1:
        raise ValueError("batch_size、max_epochs 與 patience 須為正整數")
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.use_amp and device.type == "cuda"
    checkpoint_dir, run_dir = CHECKPOINT_DIR / config.name, RUNS_DIR / config.name
    if any(
        p.exists()
        for p in (
            checkpoint_dir / "best.pt",
            checkpoint_dir / "val_probs.npy",
            run_dir / "history.json",
            run_dir / "curves.png",
        )
    ):
        raise FileExistsError("已有實驗成果，拒絕覆寫")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    mean, std = load_normalization(config.backbone)
    train_loader = make_loader("train", config, mean, std, **loader_options)
    val_loader = make_loader("val", config, mean, std, **loader_options)

    if config.strategy == "linear_probe":
        model = build_linear_probe(config.backbone).to(device)
    else:
        model = ChestXrayClassifier(AutoModel.from_pretrained(config.backbone)).to(device)

    if config.strategy == "linear_probe" and not config.weighted:
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            model.trainable_parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
    else:
        # dataset 已套用 limit，直接取標籤以免消耗洗牌用的亂數。
        criterion, optimizer = prepare_experiment(config, model, train_loader.dataset._labels)
        criterion.to(device)
    total_steps = config.max_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    stopper = EarlyStopping(config.patience)

    step_options = {} if micro_batch_size is None else {"micro_batch_size": micro_batch_size}
    history: list[dict] = []
    for epoch in range(1, config.max_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model.train()
        running, seen = 0.0, 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            scale = scaler.get_scale()
            loss = train_step(
                model,
                images,
                targets,
                criterion,
                optimizer,
                scaler,
                use_amp=use_amp,
                **step_options,
            )
            if scaler.get_scale() >= scale:
                scheduler.step()
            running += loss * len(images)
            seen += len(images)
        train_seconds = time.perf_counter() - started

        val_loss, val_probs, val_labels = evaluate(
            model, val_loader, criterion, device, use_amp=use_amp
        )
        metrics = summarize(val_labels, val_probs)
        aurocs = dict(zip(CLASSES, metrics["auroc"], strict=True))
        score = metrics["macro_auroc"]
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / seen,
                "val_loss": val_loss,
                "val_macro_auroc": score,
                "val_auroc": aurocs,
                "lr": scheduler.get_last_lr()[0],
                "train_seconds": train_seconds,
                "epoch_seconds": time.perf_counter() - started,
                "gpu_peak_gb": peak,
            }
        )
        improved = stopper.update(score, epoch)
        if improved:
            best_metrics = metrics
            best_thresholds = validation_thresholds(val_labels, val_probs)
            trainable = {k for k, p in model.named_parameters() if p.requires_grad}
            state = {k: v.cpu() for k, v in model.state_dict().items() if k in trainable}
            torch.save(
                {"config": asdict(config), "epoch": epoch, "state": state, "classes": CLASSES},
                checkpoint_dir / "best.pt",
            )
            np.save(checkpoint_dir / "val_probs.npy", val_probs)
        print(
            f"epoch {epoch:2d}  train_loss {running / seen:.4f}  val_loss {val_loss:.4f}  "
            f"val_macro_auroc {score:.4f}{'  *' if improved else ''}  "
            f"{train_seconds:.0f}s  {peak:.1f} GiB",
            flush=True,
        )
        if stopper.should_stop:
            break

    result = {
        "config": asdict(config),
        "strategy": config.strategy,
        "loss": "weighted_bce" if config.weighted else "bce",
        "pos_weight": criterion.pos_weight.tolist() if config.weighted else None,
        "classes": CLASSES,
        "normalization": {"mean": mean, "std": std},
        "amp_enabled": use_amp,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "trainable_parameters": sum(p.numel() for p in model.trainable_parameters()),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "best_epoch": stopper.best_epoch,
        "best_val_macro_auroc": stopper.best,
        "best_metrics": best_metrics,
        "best_thresholds": best_thresholds,
        "stopped_early": stopper.should_stop,
        "history": history,
        **step_options,
        **loader_options,
    }
    if config.backbone == RAD_DINO:
        result["warning"] = "預訓練看過全部 NIH 影像（含 val 與 test）"
    (run_dir / "history.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    plot_curves(history, run_dir / "curves.png")
    return result
