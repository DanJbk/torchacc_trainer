from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ml_training_lib.callbacks.metrics_history import MetricsHistoryCallback


def _trainer(epoch: int = 1):
    return SimpleNamespace(
        run_config=SimpleNamespace(is_local_process_zero=True),
        run_history=SimpleNamespace(current_epoch=epoch),
        _current_train_skip_batches=0,
        _current_eval_target="model",
    )


def test_metrics_history_callback_writes_npz_and_jsonl(tmp_path: Path) -> None:
    trainer = _trainer(epoch=1)
    callback = MetricsHistoryCallback(output_dir=tmp_path / "metrics")

    callback.on_training_run_start(trainer)
    callback.on_train_epoch_start(trainer)
    trainer.running_train_metrics = {"loss": 1.0, "accuracy": 0.5}
    callback.on_train_step_end(trainer, batch=None, batch_output=None)
    trainer.running_train_metrics = {"loss": 0.8, "accuracy": 0.6}
    callback.on_train_step_end(trainer, batch=None, batch_output=None)
    trainer.epoch_train_metrics = {"loss": 0.8, "accuracy": 0.6}
    callback.on_train_epoch_end(trainer)

    callback.on_eval_epoch_start(trainer)
    trainer.running_eval_metrics = {"loss": 0.7, "accuracy": 0.65}
    callback.on_eval_step_end(trainer, batch=None, batch_output=None)
    trainer.epoch_eval_metrics = {"loss": 0.7, "accuracy": 0.65}
    callback.on_eval_epoch_end(trainer)

    callback.on_training_run_end(trainer)

    npz_path = tmp_path / "metrics" / "metrics_history.npz"
    assert npz_path.exists()
    npz_data = np.load(npz_path, allow_pickle=True)
    assert len(npz_data["train_steps"]) == 2
    assert len(npz_data["eval_steps"]) == 1
    assert len(npz_data["train_epochs"]) == 1
    assert len(npz_data["eval_epochs"]) == 1
    assert npz_data["eval_steps"][0]["eval_target"] == "model"
    assert npz_data["eval_epochs"][0]["eval_target"] == "model"

    for filename in (
        "train_steps.jsonl",
        "eval_steps.jsonl",
        "train_epochs.jsonl",
        "eval_epochs.jsonl",
    ):
        path = tmp_path / "metrics" / filename
        assert path.exists()
        assert path.read_text(encoding="utf-8").strip()


def test_metrics_history_callback_loads_existing_history_and_appends(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        metrics_dir / "metrics_history.npz",
        train_steps=np.array([{"epoch": 1, "step_in_epoch": 1, "loss": 1.2}], dtype=object),
        eval_steps=np.array([], dtype=object),
        train_epochs=np.array([], dtype=object),
        eval_epochs=np.array([], dtype=object),
    )

    trainer = _trainer(epoch=1)
    callback = MetricsHistoryCallback(output_dir=metrics_dir)
    callback.on_training_run_start(trainer)
    callback.on_train_epoch_start(trainer)
    trainer.running_train_metrics = {"loss": 1.1}
    callback.on_train_step_end(trainer, batch=None, batch_output=None)
    callback.on_training_run_end(trainer)

    data = np.load(metrics_dir / "metrics_history.npz", allow_pickle=True)
    assert len(data["train_steps"]) == 2


def test_metrics_history_callback_can_record_loss_without_metrics_callback(tmp_path: Path) -> None:
    trainer = _trainer(epoch=1)
    callback = MetricsHistoryCallback(output_dir=tmp_path / "metrics")

    callback.on_training_run_start(trainer)
    callback.on_train_epoch_start(trainer)
    callback.on_train_step_end(
        trainer,
        batch=None,
        batch_output={"loss": torch.tensor(0.75)},
    )
    trainer.latest_train_loss = 0.75
    callback.on_train_epoch_end(trainer)
    trainer._current_eval_target = "ema"
    trainer.latest_ema_eval_loss = 0.61
    callback.on_eval_epoch_end(trainer)
    callback.on_training_run_end(trainer)

    data = np.load(tmp_path / "metrics" / "metrics_history.npz", allow_pickle=True)
    assert len(data["train_steps"]) == 1
    assert len(data["train_epochs"]) == 1
    assert len(data["eval_epochs"]) == 1
    assert data["eval_epochs"][0]["eval_target"] == "ema"
