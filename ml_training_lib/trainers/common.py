from functools import partial
from pathlib import Path
import itertools
import random
from datetime import datetime
from typing import Any

import numpy as np
import torch
from pytorch_accelerated.callbacks import (
    MoveModulesToDeviceCallback,
    PrintProgressCallback,
    TerminateOnNaNCallback,
)
from pytorch_accelerated.trainer import Trainer, TrainerPlaceholderValues
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR, LinearLR, SequentialLR, StepLR

from ml_training_lib.callbacks import (
    EvalCadenceCallback,
    LogAndPrintMetricsCallback,
    EpochProgressCallback,
    ResumeFromCheckpointCallback,
    SaveModelWithMetadataCallback,
    StatefulModelEmaCallback,
)
from ml_training_lib.config import TrainingConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class InterruptibleTrainer(Trainer):
    """
    Wraps Trainer.train with KeyboardInterrupt handling.
    On Ctrl+C, emits a custom callback event so callbacks can persist state.
    """

    def train(self, *args, **kwargs):
        self._interrupted_phase = None
        try:
            return super().train(*args, **kwargs)
        except KeyboardInterrupt:
            self._interrupted_phase = getattr(self, "_active_phase", None)
            self.print(
                "KeyboardInterrupt received. Triggering on_keyboard_interrupt callbacks."
            )
            self.callback_handler.call_event("on_keyboard_interrupt", self)
            self.print("Training interrupted by user.")
            return None

    def _run_eval_epoch(self, valid_dl, is_training: bool = True, is_intermediate: bool = False):
        self._active_phase = "eval"
        try:
            return super()._run_eval_epoch(
                valid_dl=valid_dl,
                is_training=is_training,
                is_intermediate=is_intermediate,
            )
        finally:
            self._active_phase = None

    def _run_train_epoch(self, train_dl):
        self._active_phase = "train"
        self._train_batches_completed_in_epoch = 0

        resume_epoch = int(getattr(self, "_resume_skip_epoch", -1))
        resume_skip_batches = max(int(getattr(self, "_resume_skip_train_batches", 0)), 0)
        current_epoch = int(getattr(self.run_history, "current_epoch", 1))

        self._current_train_skip_batches = 0
        if resume_skip_batches > 0 and resume_epoch == current_epoch:
            total_batches = len(train_dl)
            effective_skip = min(resume_skip_batches, total_batches)
            if effective_skip > 0:
                self.print(
                    f"Resuming epoch {current_epoch}: skipping {effective_skip} already-completed train batches."
                )
                train_dl = _SkipFirstBatchesDataLoader(train_dl, skip=effective_skip)
                self._current_train_skip_batches = effective_skip
                self._train_batches_completed_in_epoch = effective_skip
            self._resume_skip_train_batches = 0
            self._resume_skip_epoch = -1

        self.train_epoch_start()
        self._loss_tracker.reset()
        self.callback_handler.call_event(
            "on_train_epoch_start",
            self,
        )

        max_total_update_steps = self.run_config.max_num_train_steps
        updates_completed = (
            self.run_history.current_epoch - 1
        ) * self.run_config.num_update_steps_per_epoch
        reached_max_steps = False

        for step, batch in enumerate(train_dl):
            self.callback_handler.call_event(
                "on_train_step_start",
                self,
            )

            perform_gradient_update = (
                (step + 1) % self.run_config.gradient_accumulation_steps == 0
            ) or (step + 1 == len(train_dl))

            if not perform_gradient_update:
                with self._accelerator.no_sync(self.model):
                    self._perform_forward_and_backward_passes(batch, step)
            else:
                self._perform_forward_and_backward_passes(batch, step)

            if self.run_config.gradient_clip_value is not None:
                self._clip_gradients()

            if perform_gradient_update:
                self.optimizer_step()
                if (
                    self.scheduler is not None
                    and not self._accelerator.optimizer_step_was_skipped
                ):
                    self.scheduler_step()
                self.optimizer_zero_grad()

                process_updates = (
                    updates_completed
                    + (step + 1) // self.run_config.gradient_accumulation_steps
                )

                if (
                    self.run_config.max_num_train_steps is not None
                    and process_updates >= max_total_update_steps
                ):
                    reached_max_steps = True
                    if self.run_config.is_distributed:
                        reached_max_steps_tensor = torch.tensor(
                            [reached_max_steps], device=self.device
                        )
                        reached_max_steps = (
                            self.gather(reached_max_steps_tensor).any().item()
                        )
                    self._train_batches_completed_in_epoch = int(
                        step + 1 + self._current_train_skip_batches
                    )
                    break

            self._train_batches_completed_in_epoch = int(
                step + 1 + self._current_train_skip_batches
            )

        self.train_epoch_end()
        self._add_epoch_loss_to_run_history("train_loss_epoch")
        self.callback_handler.call_event(
            "on_train_epoch_end",
            self,
        )
        self._active_phase = None
        return reached_max_steps


class _SkipFirstBatchesDataLoader:
    def __init__(self, dataloader, skip: int) -> None:
        self._dataloader = dataloader
        self._skip = max(int(skip), 0)

    def __iter__(self):
        return itertools.islice(self._dataloader, self._skip, None)

    def __len__(self):
        return max(len(self._dataloader) - self._skip, 0)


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


def _build_exponential_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_gamma: float,
    steps_per_epoch: int,
):
    step_gamma = float(scheduler_gamma) ** (1.0 / max(int(steps_per_epoch), 1))
    return ExponentialLR(optimizer=optimizer, gamma=step_gamma)


def _build_scheduler_with_optional_warmup(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    scheduler_step_size_epochs: int,
    scheduler_gamma: float,
    num_epochs: int,
    steps_per_epoch: int,
    warmup_epochs: int,
    warmup_start_factor: float,
):
    steps_per_epoch = max(int(steps_per_epoch), 1)
    total_steps = max(int(num_epochs) * steps_per_epoch, 1)
    warmup_steps = max(int(warmup_epochs) * steps_per_epoch, 0)
    warmup_steps = min(warmup_steps, max(total_steps - 1, 0))

    if scheduler_name == "step_lr":
        base_scheduler = _build_step_lr_scheduler(
            optimizer=optimizer,
            scheduler_step_size_epochs=scheduler_step_size_epochs,
            scheduler_gamma=scheduler_gamma,
            steps_per_epoch=steps_per_epoch,
        )
    elif scheduler_name == "cosine":
        cosine_steps = max(total_steps - warmup_steps, 1)
        base_scheduler = CosineAnnealingLR(optimizer=optimizer, T_max=cosine_steps)
    elif scheduler_name == "exponential":
        base_scheduler = _build_exponential_scheduler(
            optimizer=optimizer,
            scheduler_gamma=scheduler_gamma,
            steps_per_epoch=steps_per_epoch,
        )
    else:
        raise ValueError(f"Unsupported scheduler_name: {scheduler_name}")

    if warmup_steps <= 0:
        return base_scheduler

    start_factor = min(max(float(warmup_start_factor), 1e-8), 1.0)
    warmup_scheduler = LinearLR(
        optimizer=optimizer,
        start_factor=start_factor,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    return SequentialLR(
        optimizer=optimizer,
        schedulers=[warmup_scheduler, base_scheduler],
        milestones=[warmup_steps],
    )


def build_scheduler_fn(training_cfg: TrainingConfig):
    return partial(
        _build_scheduler_with_optional_warmup,
        scheduler_name=training_cfg.scheduler_name,
        scheduler_step_size_epochs=training_cfg.scheduler_step_size,
        scheduler_gamma=training_cfg.scheduler_gamma,
        num_epochs=TrainerPlaceholderValues.NUM_EPOCHS,
        steps_per_epoch=TrainerPlaceholderValues.NUM_UPDATE_STEPS_PER_EPOCH,
        warmup_epochs=training_cfg.warmup_epochs,
        warmup_start_factor=training_cfg.warmup_start_factor,
    )


def _uniquify_output_dir(path: Path) -> Path:
    if not path.exists():
        return path
    index = 1
    while True:
        candidate = path.with_name(f"{path.name}_{index:02d}")
        if not candidate.exists():
            return candidate
        index += 1


def resolve_output_dir(training_cfg: TrainingConfig) -> Path:
    """
    Resolve run output directory policy.

    - Resume: write into the run directory that owns the checkpoint.
    - Fresh run: when output_dir basename equals task name, create
      <task>_YYYYMMDD_HHMMSS to avoid collisions.
    """
    configured_output_dir = Path(training_cfg.output_dir)
    resume_checkpoint = training_cfg.resume_from_checkpoint

    if resume_checkpoint is not None:
        checkpoint_path = Path(resume_checkpoint)
        resumed_output_dir = checkpoint_path.parent.parent
        training_cfg.output_dir = resumed_output_dir
        return resumed_output_dir

    task_name = str(training_cfg.task).strip().lower()
    if configured_output_dir.name.lower() == task_name:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        versioned_output_dir = configured_output_dir.with_name(f"{task_name}_{timestamp}")
        versioned_output_dir = _uniquify_output_dir(versioned_output_dir)
        training_cfg.output_dir = versioned_output_dir
        return versioned_output_dir

    training_cfg.output_dir = configured_output_dir
    return configured_output_dir


def build_common_callbacks(
    training_cfg: TrainingConfig,
    training_config_dict: dict[str, Any],
    model_config_dict: dict[str, Any],
    task_callbacks: tuple[Any, ...],
    extra_callbacks: tuple[Any, ...] = (),
):
    if training_cfg.evaluate_model_every_n_epochs > 0:
        checkpoint_watch_metric: str | None = "model_eval_loss_epoch"
    elif training_cfg.use_ema and training_cfg.evaluate_ema_model_every_n_epochs > 0:
        checkpoint_watch_metric = "ema_eval_loss_epoch"
    else:
        checkpoint_watch_metric = None

    callbacks = [
        MoveModulesToDeviceCallback,
        TerminateOnNaNCallback,
        PrintProgressCallback,
    ]
    callbacks.extend(task_callbacks)
    callbacks.extend(extra_callbacks)
    callbacks.append(
        EvalCadenceCallback(
            evaluate_model_every_n_epochs=training_cfg.evaluate_model_every_n_epochs,
        )
    )
    if training_cfg.use_ema:
        callbacks.append(
            StatefulModelEmaCallback(
                decay=training_cfg.ema_decay,
                evaluate_during_training=False,
                evaluate_every_n_epochs=training_cfg.evaluate_ema_model_every_n_epochs,
                save_path=str(Path(training_cfg.output_dir) / "checkpoints" / "ema_model.pt"),
            )
        )
    callbacks.append(EpochProgressCallback())
    # callbacks.append(LogMetricsCallback)
    callbacks.append(
        LogAndPrintMetricsCallback()
    )  # Use our custom callback that inherits from LogMetricsCallback to print metrics in a cleaner way
    callbacks.append(
        SaveModelWithMetadataCallback(
            checkpoint_dir=Path(training_cfg.output_dir) / "checkpoints",
            save_every_n_epochs=training_cfg.checkpoint_every_n_epochs,
            training_config_dict=training_config_dict,
            model_config_dict=model_config_dict,
            watch_metric=checkpoint_watch_metric,
        )
    )
    callbacks.append(
        ResumeFromCheckpointCallback(
            checkpoint_path=training_cfg.resume_from_checkpoint,
            target_total_epochs=training_cfg.num_epochs,
        )
    )
    return tuple(callbacks)
