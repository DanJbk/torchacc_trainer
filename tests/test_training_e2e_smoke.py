from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset, TensorDataset

from ml_training_lib.config import ModelConfig, TrainingConfig
from ml_training_lib.data import MNISTDatasets
from ml_training_lib.trainers.classification import run_classification_training
from ml_training_lib.trainers.diffusion import run_diffusion_training
from ml_training_lib.trainers.segmentation import run_segmentation_training


class ImageOnlyDataset(Dataset):
    def __init__(self, images: torch.Tensor) -> None:
        self.images = images

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.images[idx]


def _base_training_cfg(task: str, output_dir: Path, task_callbacks: tuple[str, ...]) -> TrainingConfig:
    return TrainingConfig(
        task=task,
        model_config_path=Path(f"configs/models/{task}_test.toml"),
        output_dir=output_dir,
        num_epochs=1,
        batch_size=8,
        eval_batch_size=8,
        learning_rate=1e-3,
        num_workers=0,
        scheduler_name="step_lr",
        scheduler_step_size=2,
        scheduler_gamma=0.5,
        warmup_epochs=0,
        warmup_start_factor=0.1,
        checkpoint_every_n_epochs=1,
        task_callbacks=task_callbacks,
        seed=123,
    )


@pytest.mark.parametrize("num_train,num_eval", [(24, 8)])
def test_classification_training_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, num_train: int, num_eval: int) -> None:
    import ml_training_lib.trainers.classification as classification_module

    x_train = torch.rand(num_train, 1, 28, 28)
    y_train = torch.randint(low=0, high=10, size=(num_train,))
    x_eval = torch.rand(num_eval, 1, 28, 28)
    y_eval = torch.randint(low=0, high=10, size=(num_eval,))

    datasets = MNISTDatasets(
        train=TensorDataset(x_train, y_train),
        eval=TensorDataset(x_eval, y_eval),
    )
    monkeypatch.setattr(classification_module, "get_classification_datasets", lambda data_root: datasets)

    output_dir = tmp_path / "runs" / "classification"
    training_cfg = _base_training_cfg(
        task="classification",
        output_dir=output_dir,
        task_callbacks=("metrics_classification", "train_health"),
    )
    model_cfg = ModelConfig(task="classification", model_name="simple_cnn", params={"num_classes": 10})

    trainer = run_classification_training(
        training_cfg=training_cfg,
        model_cfg=model_cfg,
        training_config_dict={"task": "classification"},
        model_config_dict={"task": "classification", "model_name": "simple_cnn"},
    )

    checkpoint_dir = Path(training_cfg.output_dir) / "checkpoints"
    assert (checkpoint_dir / "latest.pt").exists()
    assert (checkpoint_dir / "epoch_1.pt").exists()
    assert (checkpoint_dir / "best.pt").exists()
    assert float(getattr(trainer, "latest_train_loss", 0.0)) > 0.0
    assert float(getattr(trainer, "latest_model_eval_loss", 0.0)) > 0.0


@pytest.mark.parametrize("num_train,num_eval", [(24, 8)])
def test_segmentation_training_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, num_train: int, num_eval: int) -> None:
    import ml_training_lib.trainers.segmentation as segmentation_module

    x_train = torch.rand(num_train, 1, 28, 28)
    m_train = (x_train > 0.5).float()
    x_eval = torch.rand(num_eval, 1, 28, 28)
    m_eval = (x_eval > 0.5).float()

    datasets = MNISTDatasets(
        train=TensorDataset(x_train, m_train),
        eval=TensorDataset(x_eval, m_eval),
    )
    monkeypatch.setattr(segmentation_module, "get_segmentation_datasets", lambda data_root: datasets)

    output_dir = tmp_path / "runs" / "segmentation"
    training_cfg = _base_training_cfg(
        task="segmentation",
        output_dir=output_dir,
        task_callbacks=("metrics_segmentation", "train_health"),
    )
    model_cfg = ModelConfig(
        task="segmentation",
        model_name="simple_segnet",
        params={"in_channels": 1, "out_channels": 1},
    )

    trainer = run_segmentation_training(
        training_cfg=training_cfg,
        model_cfg=model_cfg,
        training_config_dict={"task": "segmentation"},
        model_config_dict={"task": "segmentation", "model_name": "simple_segnet"},
    )

    checkpoint_dir = Path(training_cfg.output_dir) / "checkpoints"
    assert (checkpoint_dir / "latest.pt").exists()
    assert (checkpoint_dir / "epoch_1.pt").exists()
    assert (checkpoint_dir / "best.pt").exists()
    assert float(getattr(trainer, "latest_train_loss", 0.0)) > 0.0
    assert float(getattr(trainer, "latest_model_eval_loss", 0.0)) > 0.0


@pytest.mark.parametrize("num_train,num_eval", [(24, 8)])
def test_diffusion_training_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, num_train: int, num_eval: int) -> None:
    import ml_training_lib.trainers.diffusion as diffusion_module

    x_train = torch.rand(num_train, 1, 28, 28)
    x_eval = torch.rand(num_eval, 1, 28, 28)
    datasets = MNISTDatasets(
        train=ImageOnlyDataset(x_train),
        eval=ImageOnlyDataset(x_eval),
    )
    monkeypatch.setattr(diffusion_module, "get_diffusion_datasets", lambda data_root: datasets)

    output_dir = tmp_path / "runs" / "diffusion"
    training_cfg = _base_training_cfg(
        task="diffusion",
        output_dir=output_dir,
        task_callbacks=("metrics_diffusion", "train_health"),
    )
    training_cfg = replace(training_cfg, diffusion_num_timesteps=16)
    model_cfg = ModelConfig(
        task="diffusion",
        model_name="simple_denoiser",
        params={"hidden_channels": 16, "max_timesteps": 1000},
    )

    trainer = run_diffusion_training(
        training_cfg=training_cfg,
        model_cfg=model_cfg,
        training_config_dict={"task": "diffusion"},
        model_config_dict={"task": "diffusion", "model_name": "simple_denoiser"},
    )

    checkpoint_dir = Path(training_cfg.output_dir) / "checkpoints"
    assert (checkpoint_dir / "latest.pt").exists()
    assert (checkpoint_dir / "epoch_1.pt").exists()
    assert (checkpoint_dir / "best.pt").exists()
    assert float(getattr(trainer, "latest_train_loss", 0.0)) > 0.0
    assert float(getattr(trainer, "latest_model_eval_loss", 0.0)) > 0.0
