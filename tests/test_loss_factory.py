from pathlib import Path

import pytest
import torch.nn as nn

from ml_training_lib.config import TrainingConfig
from ml_training_lib.losses import build_loss


def _cfg(task: str, loss_name: str | None = None, loss_params: dict | None = None) -> TrainingConfig:
    return TrainingConfig(
        task=task,
        model_config_path=Path("configs/models/dummy.toml"),
        output_dir=Path("runs/dummy"),
        loss_name=loss_name,
        loss_params=loss_params or {},
    )


def test_default_loss_per_task() -> None:
    assert isinstance(build_loss(_cfg("classification")), nn.CrossEntropyLoss)
    assert isinstance(build_loss(_cfg("segmentation")), nn.BCEWithLogitsLoss)
    assert isinstance(build_loss(_cfg("diffusion")), nn.MSELoss)


def test_custom_loss_name_and_params() -> None:
    loss = build_loss(_cfg("classification", loss_name="smooth_l1", loss_params={"beta": 0.25}))
    assert isinstance(loss, nn.SmoothL1Loss)
    assert loss.beta == 0.25


def test_invalid_loss_params_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Invalid loss_params"):
        build_loss(_cfg("segmentation", loss_name="bce_with_logits", loss_params={"unknown": 1}))
