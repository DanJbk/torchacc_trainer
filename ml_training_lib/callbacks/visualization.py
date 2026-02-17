from pathlib import Path

import torch
from pytorch_accelerated.callbacks import TrainerCallback

from ml_training_lib.visualization import (
    save_classification_visualization,
    save_diffusion_visualization,
    save_segmentation_visualization,
)


def _current_epoch(trainer) -> int:
    run_history = getattr(trainer, "run_history", None)
    if run_history is None:
        return 1
    return int(getattr(run_history, "current_epoch", 1))


def _is_local_process_zero(trainer) -> bool:
    run_config = getattr(trainer, "run_config", None)
    return bool(getattr(run_config, "is_local_process_zero", True))


class ClassificationVisualizationCallback(TrainerCallback):
    def __init__(self, output_dir: Path, max_samples: int = 8) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.max_samples = max_samples
        self._cached = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        self._cached = None

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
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
        if not _is_local_process_zero(trainer):
            return
        if self._cached is None:
            return
        epoch = _current_epoch(trainer)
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
        self._cached = None

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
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
        if not _is_local_process_zero(trainer):
            return
        if self._cached is None:
            return
        epoch = _current_epoch(trainer)
        save_path = self.output_dir / f"segmentation_epoch_{epoch}.png"
        save_segmentation_visualization(*self._cached, output_path=save_path, max_samples=self.max_samples)


class DiffusionVisualizationCallback(TrainerCallback):
    def __init__(self, output_dir: Path, max_samples: int = 4) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.max_samples = max_samples
        self._cached = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        self._cached = None

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        if self._cached is not None:
            return
        if not _is_local_process_zero(trainer):
            return

        clean = batch if isinstance(batch, torch.Tensor) else batch[0]
        clean = clean[: self.max_samples]

        if hasattr(trainer, "full_denoise_from_clean"):
            noisy, denoised = trainer.full_denoise_from_clean(clean)
        else:
            noisy = batch_output["noisy_images"][: self.max_samples]
            pred_noise = batch_output["pred_noise"][: self.max_samples]
            denoised = noisy - pred_noise

        self._cached = (
            clean.detach().cpu(),
            noisy.detach().cpu(),
            denoised.detach().cpu(),
        )

    def on_eval_epoch_end(self, trainer, **kwargs):
        if not _is_local_process_zero(trainer):
            return
        if self._cached is None:
            return
        epoch = _current_epoch(trainer)
        save_path = self.output_dir / f"diffusion_epoch_{epoch}.png"
        save_diffusion_visualization(*self._cached, output_path=save_path, max_samples=self.max_samples)
