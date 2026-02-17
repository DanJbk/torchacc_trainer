from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from pytorch_accelerated.trainer import Trainer

from ml_training_lib.callbacks import (
    SegmentationMetricsCallback,
    SegmentationVisualizationCallback,
)
from ml_training_lib.config import ModelConfig, TrainingConfig
from ml_training_lib.data import get_segmentation_datasets
from ml_training_lib.models import build_model

from .common import build_common_callbacks, build_optimizer, build_scheduler_fn


class SegmentationTrainer(Trainer):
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


def run_segmentation_training(
    training_cfg: TrainingConfig,
    model_cfg: ModelConfig,
    training_config_dict: dict[str, Any],
    model_config_dict: dict[str, Any],
) -> SegmentationTrainer:
    torch.manual_seed(training_cfg.seed)

    output_dir = Path(training_cfg.output_dir)
    viz_dir = output_dir / "visualizations" / "segmentation"
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = get_segmentation_datasets(data_root=str(output_dir / "datasets"))
    model = build_model(model_cfg)
    optimizer = build_optimizer(model, training_cfg)
    loss_func = nn.BCEWithLogitsLoss()

    task_callbacks = (
        SegmentationMetricsCallback(threshold=0.5),
        SegmentationVisualizationCallback(
            output_dir=viz_dir,
            max_samples=max(1, min(training_cfg.visualization_num_samples, 8)),
            threshold=0.5,
        ),
    )

    callbacks = build_common_callbacks(
        training_cfg=training_cfg,
        training_config_dict=training_config_dict,
        model_config_dict=model_config_dict,
        task_callbacks=task_callbacks,
    )

    trainer = SegmentationTrainer(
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
