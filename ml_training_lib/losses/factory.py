from typing import Any, Callable

import torch.nn as nn

from ml_training_lib.config import TrainingConfig

LossBuilder = Callable[[dict[str, Any]], nn.Module]


def _build_cross_entropy(params: dict[str, Any]) -> nn.Module:
    return nn.CrossEntropyLoss(**params)


def _build_bce_with_logits(params: dict[str, Any]) -> nn.Module:
    return nn.BCEWithLogitsLoss(**params)


def _build_mse(params: dict[str, Any]) -> nn.Module:
    return nn.MSELoss(**params)


def _build_l1(params: dict[str, Any]) -> nn.Module:
    return nn.L1Loss(**params)


def _build_smooth_l1(params: dict[str, Any]) -> nn.Module:
    return nn.SmoothL1Loss(**params)


LOSS_BUILDERS: dict[str, LossBuilder] = {
    "cross_entropy": _build_cross_entropy,
    "bce_with_logits": _build_bce_with_logits,
    "mse": _build_mse,
    "l1": _build_l1,
    "smooth_l1": _build_smooth_l1,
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
        return builder(params)
    except TypeError as exc:
        raise ValueError(f"Invalid loss_params for loss '{loss_name}': {params}") from exc
