from pathlib import Path

import torch
from pytorch_accelerated.callbacks import TrainerCallback

from ml_training_lib.samplers import sample_ddpm_from_clean, sample_ddpm_from_noise
from ml_training_lib.visualization import (
    save_classification_visualization,
    save_diffusion_visualization,
    save_segmentation_visualization,
)
from .utils import current_epoch, is_local_process_zero


def _skip_ema_eval(trainer) -> bool:
    return str(getattr(trainer, "_current_eval_target", "model")).lower() == "ema"


class ClassificationVisualizationCallback(TrainerCallback):
    def __init__(self, output_dir: Path, max_samples: int = 8) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.max_samples = max_samples
        self._cached = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        if _skip_ema_eval(trainer):
            return
        self._cached = None

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        if _skip_ema_eval(trainer):
            return
        if self._cached is not None:
            return
        images, targets = batch
        preds = batch_output["model_outputs"].argmax(dim=-1)
        self._cached = (
            images.detach().cpu(),
            targets.detach().cpu(),
            preds.detach().cpu(),
        )

    def on_eval_epoch_end(self, trainer, **kwargs):
        if _skip_ema_eval(trainer):
            return
        if not is_local_process_zero(trainer):
            return
        if self._cached is None:
            return
        epoch = current_epoch(trainer)
        save_path = self.output_dir / f"classification_epoch_{epoch}.png"
        save_classification_visualization(*self._cached, output_path=save_path, max_samples=self.max_samples)


class SegmentationVisualizationCallback(TrainerCallback):
    def __init__(self, output_dir: Path, max_samples: int = 4, threshold: float = 0.5) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.max_samples = max_samples
        self.threshold = threshold
        self._cached = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        if _skip_ema_eval(trainer):
            return
        self._cached = None

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        if _skip_ema_eval(trainer):
            return
        if self._cached is not None:
            return
        images, masks = batch
        pred_masks = (torch.sigmoid(batch_output["model_outputs"]) > self.threshold).float()
        self._cached = (
            images.detach().cpu(),
            pred_masks.detach().cpu(),
            masks.detach().cpu(),
        )

    def on_eval_epoch_end(self, trainer, **kwargs):
        if _skip_ema_eval(trainer):
            return
        if not is_local_process_zero(trainer):
            return
        if self._cached is None:
            return
        epoch = current_epoch(trainer)
        save_path = self.output_dir / f"segmentation_epoch_{epoch}.png"
        save_segmentation_visualization(*self._cached, output_path=save_path, max_samples=self.max_samples)


class DiffusionVisualizationCallback(TrainerCallback):
    def __init__(self, output_dir: Path, max_samples: int = 4) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.max_samples = max_samples
        self._cached = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        if _skip_ema_eval(trainer):
            return
        self._cached = None

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        if _skip_ema_eval(trainer):
            return
        if self._cached is not None:
            return
        if not is_local_process_zero(trainer):
            return

        clean = batch if isinstance(batch, torch.Tensor) else batch[0]
        clean = clean[: self.max_samples]

        noisy, denoised = sample_ddpm_from_clean(
            model=trainer.model,
            clean_images=clean,
            num_timesteps=int(getattr(trainer, "num_timesteps", 100)),
            alphas_cumprod=trainer.alphas_cumprod,
            alphas_cumprod_prev=trainer.alphas_cumprod_prev,
        )
        pure_noise, sampled = sample_ddpm_from_noise(
            model=trainer.model,
            sample_shape=clean.shape,
            device=clean.device,
            num_timesteps=int(getattr(trainer, "num_timesteps", 100)),
            alphas_cumprod=trainer.alphas_cumprod,
            alphas_cumprod_prev=trainer.alphas_cumprod_prev,
        )

        self._cached = (
            clean.detach().cpu(),
            noisy.detach().cpu(),
            denoised.detach().cpu(),
            pure_noise.detach().cpu(),
            sampled.detach().cpu(),
        )

    def on_eval_epoch_end(self, trainer, **kwargs):
        if _skip_ema_eval(trainer):
            return
        if not is_local_process_zero(trainer):
            return
        if self._cached is None:
            return
        epoch = current_epoch(trainer)
        save_path = self.output_dir / f"diffusion_epoch_{epoch}.png"
        save_diffusion_visualization(
            self._cached[0],
            self._cached[1],
            self._cached[2],
            output_path=save_path,
            max_samples=self.max_samples,
            pure_noise_images=self._cached[3],
            sampled_images=self._cached[4],
        )
