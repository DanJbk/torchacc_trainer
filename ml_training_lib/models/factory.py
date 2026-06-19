import torch.nn as nn

from ml_training_lib.config import ModelConfig

from .simple_classification_model import SimpleClassificationCNN
from .simple_diffusion_model import SimpleDiffusionDenoiser
from .simple_segmentation_model import SimpleSegmentationNet


def build_model(model_cfg: ModelConfig) -> nn.Module:
    if model_cfg.task == "classification":
        if model_cfg.model_name != "simple_cnn":
            raise ValueError(f"Unsupported classification model: {model_cfg.model_name}")
        return SimpleClassificationCNN(**model_cfg.params)

    if model_cfg.task == "segmentation":
        if model_cfg.model_name != "simple_segnet":
            raise ValueError(f"Unsupported segmentation model: {model_cfg.model_name}")
        return SimpleSegmentationNet(**model_cfg.params)

    if model_cfg.task == "diffusion":
        if model_cfg.model_name != "simple_denoiser":
            raise ValueError(f"Unsupported diffusion model: {model_cfg.model_name}")
        return SimpleDiffusionDenoiser(**model_cfg.params)

    raise ValueError(f"Unsupported task: {model_cfg.task}")
