"""M4 任務隔離、成果核對和 CUDA 分段更新。"""

import copy
import importlib
import json
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from chestxraylab import dataset
from chestxraylab.data import CLASSES
from chestxraylab.evaluation import summarize, validation_thresholds
from chestxraylab.train import TrainConfig
from chestxraylab.train_step import train_step
from scripts import m4_preflight

job = importlib.import_module("scripts.08_train_m4")


def test_job_scope(monkeypatch):
    monkeypatch.delenv("AI_FLOW_JOB_RUN", raising=False)
    with pytest.raises(SystemExit, match="jobs.py"):
        job.main()
    jobs = tomllib.loads((Path(__file__).parents[1] / "ai-flow.toml").read_text("utf8"))["jobs"]
    for name in m4_preflight.STRATEGIES:
        rule = jobs[name]
        assert rule["home_only"] and rule["args"] == [name]
        assert "acceptance/test_t09.py" in rule["tests"]
        assert set(rule["outputs"]) == {
            p.replace("weighted_probe", name) for p in m4_preflight.M3_OUTPUTS
        }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="正式任務必須有 CUDA")
def test_amp_micro_batches_cuda():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        net = torch.nn.Linear(8, 14).cuda()
        split = copy.deepcopy(net)
        x = torch.randn(19, 8, device="cuda")
        y = torch.randint(2, (19, 14), device="cuda").float()
        criterion = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.arange(1, 15, device="cuda").float()
        )
        before = net.weight.detach().clone()
        losses = []
        for model, size in [(net, None), (split, 16)]:
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            scaler = torch.amp.GradScaler("cuda", init_scale=128)
            losses.append(
                train_step(model, x, y, criterion, opt, scaler, use_amp=True, micro_batch_size=size)
            )
        assert not torch.equal(net.weight, before)
        assert losses[0] == pytest.approx(losses[1], abs=1e-4)
        for a, b in zip(net.parameters(), split.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=5e-5, rtol=1e-4)


def test_verify_result_ties_predictions_to_history(tmp_path, monkeypatch):
    config = TrainConfig(name="m4_lora", strategy="lora", weighted=True)
    labels = np.array([[0] * 14, [1] * 14], dtype=np.int8)
    monkeypatch.setattr(
        dataset, "load_split_frame", lambda split: pd.DataFrame(labels, columns=CLASSES)
    )
    probs = np.array([[0.2] * 14, [0.8] * 14])
    run = tmp_path / "reports/runs/m4_lora"
    base = run.parent / "weighted_probe"
    ck = tmp_path / "checkpoints/m4_lora"
    for folder in (run, base, ck):
        folder.mkdir(parents=True)
    result = dict(
        classes=CLASSES,
        pos_weight=[1] * 14,
        train_images=2,
        val_images=2,
        normalization={"mean": (0, 0, 0)},
        device="fake",
        amp_enabled=True,
        loss="weighted_bce",
        strategy="lora",
        micro_batch_size=16,
        config=asdict(config),
        trainable_parameters=305678,
        best_epoch=1,
        best_val_macro_auroc=1.0,
        best_metrics=summarize(labels, probs),
        best_thresholds=validation_thresholds(labels, probs),
        history=[
            dict(
                epoch=1,
                val_macro_auroc=1.0,
                train_seconds=1,
                epoch_seconds=2,
                gpu_peak_gb=1,
                train_loss=1,
                val_loss=1,
            )
        ],
    )
    for folder in (run, base):
        (folder / "history.json").write_text(json.dumps(result), encoding="utf8")
    torch.save(
        dict(
            config=asdict(config), epoch=1, classes=CLASSES, state={"params": torch.zeros(305678)}
        ),
        ck / "best.pt",
    )
    Image.new("RGB", (1, 1)).save(run / "curves.png")
    np.save(ck / "val_probs.npy", probs)
    job.verify_result(tmp_path, config, result, 16)
    np.save(ck / "val_probs.npy", probs[::-1])
    with pytest.raises(ValueError, match="預測"):
        job.verify_result(tmp_path, config, result, 16)
