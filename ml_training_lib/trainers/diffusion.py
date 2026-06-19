from typing import Any

import torch

from ml_training_lib.callbacks import build_task_callbacks
from ml_training_lib.config import ModelConfig, TrainingConfig
from ml_training_lib.data import get_mnist_diffusion_datasets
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


class DiffusionTrainer(InterruptibleTrainer):
    def __init__(self, *args, num_timesteps: int = 100, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_timesteps = num_timesteps
        self._init_noise_schedule()

    def _init_noise_schedule(self) -> None:
        self.betas = torch.linspace(1e-4, 0.02, self.num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1), self.alphas_cumprod[:-1]])

    def _extract_clean_images(self, batch):
        if isinstance(batch, torch.Tensor):
            return batch
        if isinstance(batch, (tuple, list)):
            return batch[0]
        raise TypeError(f"Unsupported diffusion batch type: {type(batch)}")

    def _noise_batch(self, clean_images: torch.Tensor):
        batch_size = clean_images.shape[0]
        timesteps = torch.randint(
            low=0,
            high=self.num_timesteps,
            size=(batch_size,),
            device=clean_images.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(clean_images)

        alpha_bar = self.alphas_cumprod.to(clean_images.device)
        alpha_t = alpha_bar[timesteps].view(-1, 1, 1, 1)
        noisy = torch.sqrt(alpha_t) * clean_images + torch.sqrt(1.0 - alpha_t) * noise
        return noisy, noise, timesteps

    def calculate_train_batch_loss(self, batch) -> dict[str, Any]:
        clean_images = self._extract_clean_images(batch)
        noisy_images, true_noise, timesteps = self._noise_batch(clean_images)
        pred_noise = self.model(noisy_images, timesteps)
        loss = self.loss_func(pred_noise, true_noise)
        return {
            "loss": loss,
            "model_outputs": pred_noise,
            "batch_size": clean_images.size(0),
            "pred_noise": pred_noise,
            "true_noise": true_noise,
            "noisy_images": noisy_images,
        }

    def calculate_eval_batch_loss(self, batch) -> dict[str, Any]:
        with torch.no_grad():
            clean_images = self._extract_clean_images(batch)
            noisy_images, true_noise, timesteps = self._noise_batch(clean_images)
            pred_noise = self.model(noisy_images, timesteps)
            loss = self.loss_func(pred_noise, true_noise)
        return {
            "loss": loss,
            "model_outputs": pred_noise,
            "batch_size": clean_images.size(0),
            "pred_noise": pred_noise,
            "true_noise": true_noise,
            "noisy_images": noisy_images,
        }


def run_diffusion_training(
    training_cfg: TrainingConfig,
    model_cfg: ModelConfig,
    training_config_dict: dict[str, Any],
    model_config_dict: dict[str, Any],
    extra_callbacks: tuple[Any, ...] = (),
) -> DiffusionTrainer:
    seed_everything(training_cfg.seed)

    output_dir = resolve_output_dir(training_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_config_dict["output_dir"] = str(output_dir)

    datasets = get_mnist_diffusion_datasets(data_root=str(output_dir / "datasets"))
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

    trainer = DiffusionTrainer(
        model=model,
        optimizer=optimizer,
        loss_func=loss_func,
        callbacks=callbacks,
        num_timesteps=training_cfg.diffusion_num_timesteps,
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
