from typing import Any, Callable

import torch.nn as nn

from ml_training_lib.config import TrainingConfig


LOSS_BUILDERS: dict[str, type[nn.Module]] = {
    "cross_entropy": nn.CrossEntropyLoss,
    "bce_with_logits": nn.BCEWithLogitsLoss,
    "mse": nn.MSELoss,
    "l1": nn.L1Loss,
    "smooth_l1": nn.SmoothL1Loss,
}


TASK_DEFAULT_LOSS: dict[str, str] = {
    "classification": "cross_entropy",
    "segmentation": "bce_with_logits",
    "diffusion": "mse",
}


def build_loss(training_cfg: TrainingConfig) -> nn.Module:
    task = training_cfg.task.lower()
    configured_name = training_cfg.loss_name or TASK_DEFAULT_LOSS.get(task)
    if configured_name is None:
        raise ValueError(f"No default loss configured for task: {task}")
    loss_name = configured_name.lower()

    builder = LOSS_BUILDERS.get(loss_name)
    if builder is None:
        raise ValueError(
            f"Unsupported loss_name '{loss_name}'. "
            f"Supported values: {sorted(LOSS_BUILDERS.keys())}"
        )

    params = dict(training_cfg.loss_params)
    try:
        return builder(**params)
    except TypeError as exc:
        raise ValueError(f"Invalid loss_params for loss '{loss_name}': {params}") from exc
