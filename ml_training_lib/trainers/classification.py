from typing import Any

import torch

from ml_training_lib.callbacks import build_task_callbacks
from ml_training_lib.config import ModelConfig, TrainingConfig
from ml_training_lib.data import get_mnist_classification_dataset
from ml_training_lib.losses import build_loss
from ml_training_lib.models import build_model

from .common import (
    InterruptibleTrainer,
    build_common_callbacks,
    build_optimizer,
    build_scheduler_fn,
    resolve_output_dir,
    seed_everything,
)


class ClassificationTrainer(InterruptibleTrainer):
    def calculate_train_batch_loss(self, batch) -> dict[str, Any]:
        xb, yb = batch
        logits = self.model(xb)
        loss = self.loss_func(logits, yb)
        return {
            "loss": loss,
            "model_outputs": logits,
            "batch_size": yb.size(0),
        }

    def calculate_eval_batch_loss(self, batch) -> dict[str, Any]:
        with torch.no_grad():
            xb, yb = batch
            logits = self.model(xb)
            loss = self.loss_func(logits, yb)
        return {
            "loss": loss,
            "model_outputs": logits,
            "batch_size": yb.size(0),
        }


def run_classification_training(
    training_cfg: TrainingConfig,
    model_cfg: ModelConfig,
    training_config_dict: dict[str, Any],
    model_config_dict: dict[str, Any],
    extra_callbacks: tuple[Any, ...] = (),
) -> ClassificationTrainer:
    seed_everything(training_cfg.seed)

    output_dir = resolve_output_dir(training_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_config_dict["output_dir"] = str(output_dir)

    datasets = get_mnist_classification_dataset(data_root=str(output_dir / "datasets"))
    model = build_model(model_cfg)
    optimizer = build_optimizer(model, training_cfg)
    loss_func = build_loss(training_cfg)

    task_callbacks = build_task_callbacks(
        task=training_cfg.task,
        training_cfg=training_cfg,
        output_dir=output_dir,
    )

    callbacks = build_common_callbacks(
        training_cfg=training_cfg,
        training_config_dict=training_config_dict,
        model_config_dict=model_config_dict,
        task_callbacks=task_callbacks,
        extra_callbacks=extra_callbacks,
    )

    trainer = ClassificationTrainer(
        model=model,
        optimizer=optimizer,
        loss_func=loss_func,
        callbacks=callbacks,
    )

    eval_batch_size = training_cfg.eval_batch_size or training_cfg.batch_size

    trainer.train(
        train_dataset=datasets.train,
        eval_dataset=datasets.eval,
        num_epochs=training_cfg.num_epochs,
        per_device_batch_size=training_cfg.batch_size,
        train_dataloader_kwargs={
            "num_workers": training_cfg.num_workers,
            "pin_memory": True,
        },
        eval_dataloader_kwargs={
            "num_workers": training_cfg.num_workers,
            "pin_memory": True,
            "batch_size": eval_batch_size,
        },
        create_scheduler_fn=build_scheduler_fn(training_cfg),
    )

    return trainer
