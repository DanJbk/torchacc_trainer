from functools import partial
from pathlib import Path
from typing import Any

import torch
from pytorch_accelerated.callbacks import (
    MoveModulesToDeviceCallback,
    PrintProgressCallback,
    TerminateOnNaNCallback,
)
from pytorch_accelerated.trainer import TrainerPlaceholderValues
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR, StepLR

from ml_training_lib.callbacks import (
    CheckpointCallback,
    EpochProgressCallback,
    ResumeFromCheckpointCallback,
)
from ml_training_lib.config import TrainingConfig


def build_optimizer(model: torch.nn.Module, training_cfg: TrainingConfig) -> torch.optim.Optimizer:
    return AdamW(
        model.parameters(),
        lr=training_cfg.learning_rate,
        weight_decay=training_cfg.weight_decay,
    )


def _build_step_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_step_size_epochs: int,
    scheduler_gamma: float,
    steps_per_epoch: int,
):
    step_size = max(int(scheduler_step_size_epochs) * max(int(steps_per_epoch), 1), 1)
    return StepLR(optimizer=optimizer, step_size=step_size, gamma=scheduler_gamma)


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    steps_per_epoch: int,
):
    t_max = max(int(num_epochs) * max(int(steps_per_epoch), 1), 1)
    return CosineAnnealingLR(optimizer=optimizer, T_max=t_max)


def _build_exponential_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_gamma: float,
    steps_per_epoch: int,
):
    step_gamma = float(scheduler_gamma) ** (1.0 / max(int(steps_per_epoch), 1))
    return ExponentialLR(optimizer=optimizer, gamma=step_gamma)


def build_scheduler_fn(training_cfg: TrainingConfig):
    name = training_cfg.scheduler_name

    if name == "step_lr":
        return partial(
            _build_step_lr_scheduler,
            scheduler_step_size_epochs=training_cfg.scheduler_step_size,
            scheduler_gamma=training_cfg.scheduler_gamma,
            steps_per_epoch=TrainerPlaceholderValues.NUM_UPDATE_STEPS_PER_EPOCH,
        )

    if name == "cosine":
        return partial(
            _build_cosine_scheduler,
            num_epochs=TrainerPlaceholderValues.NUM_EPOCHS,
            steps_per_epoch=TrainerPlaceholderValues.NUM_UPDATE_STEPS_PER_EPOCH,
        )

    if name == "exponential":
        return partial(
            _build_exponential_scheduler,
            scheduler_gamma=training_cfg.scheduler_gamma,
            steps_per_epoch=TrainerPlaceholderValues.NUM_UPDATE_STEPS_PER_EPOCH,
        )

    raise ValueError(f"Unsupported scheduler_name: {name}")


def build_common_callbacks(
    training_cfg: TrainingConfig,
    training_config_dict: dict[str, Any],
    model_config_dict: dict[str, Any],
    task_callbacks: tuple[Any, ...],
):
    callbacks = [
        MoveModulesToDeviceCallback,
        TerminateOnNaNCallback,
        PrintProgressCallback,
    ]
    callbacks.append(EpochProgressCallback())
    callbacks.extend(task_callbacks)
    callbacks.append(
        CheckpointCallback(
            checkpoint_dir=Path(training_cfg.output_dir) / "checkpoints",
            save_every_n_epochs=training_cfg.checkpoint_every_n_epochs,
            training_config_dict=training_config_dict,
            model_config_dict=model_config_dict,
        )
    )
    callbacks.append(
        ResumeFromCheckpointCallback(
            checkpoint_path=training_cfg.resume_from_checkpoint,
            target_total_epochs=training_cfg.num_epochs,
        )
    )
    return tuple(callbacks)
