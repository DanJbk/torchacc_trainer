from pathlib import Path

import pytest

from ml_training_lib.callbacks.factory import build_task_callbacks
from ml_training_lib.config import TrainingConfig


def _training_cfg(task: str, callbacks: tuple[str, ...]) -> TrainingConfig:
    return TrainingConfig(
        task=task,
        model_config_path=Path("configs/models/dummy.toml"),
        output_dir=Path("runs/dummy"),
        task_callbacks=callbacks,
    )


def test_task_callbacks_are_built_in_static_order() -> None:
    cfg = _training_cfg(
        task="classification",
        callbacks=("visualization_classification", "metrics_classification", "train_health"),
    )

    callbacks = build_task_callbacks("classification", cfg, Path("runs/classification"))
    names = [type(cb).__name__ for cb in callbacks]

    assert names == [
        "ClassificationMetricsCallback",
        "TrainHealthCallback",
        "ClassificationVisualizationCallback",
    ]


def test_unknown_callback_name_raises() -> None:
    cfg = _training_cfg(task="classification", callbacks=("does_not_exist",))

    with pytest.raises(ValueError, match="Unknown task_callbacks"):
        build_task_callbacks("classification", cfg, Path("runs/classification"))


def test_incompatible_callback_for_task_raises() -> None:
    cfg = _training_cfg(task="segmentation", callbacks=("visualization_classification",))

    with pytest.raises(ValueError, match="not supported for task"):
        build_task_callbacks("segmentation", cfg, Path("runs/segmentation"))


def test_default_callbacks_are_used_when_not_configured() -> None:
    cfg = _training_cfg(task="diffusion", callbacks=())

    callbacks = build_task_callbacks("diffusion", cfg, Path("runs/diffusion"))
    names = [type(cb).__name__ for cb in callbacks]

    assert names == [
        "DiffusionMetricsCallback",
        "TrainHealthCallback",
        "MetricsHistoryCallback",
        "DiffusionVisualizationCallback",
    ]


def test_task_agnostic_metrics_history_callback_supported_for_all_tasks() -> None:
    cfg = _training_cfg(task="segmentation", callbacks=("metrics_history",))
    callbacks = build_task_callbacks("segmentation", cfg, Path("runs/segmentation"))
    names = [type(cb).__name__ for cb in callbacks]
    assert names == ["MetricsHistoryCallback"]
