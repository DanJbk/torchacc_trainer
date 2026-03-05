from pathlib import Path

from ml_training_lib.config import TrainingConfig
from ml_training_lib.trainers.common import resolve_output_dir


def _cfg(output_dir: Path, resume_from_checkpoint: Path | None = None) -> TrainingConfig:
    return TrainingConfig(
        task="classification",
        model_config_path=Path("configs/models/classification_mnist.toml"),
        output_dir=output_dir,
        resume_from_checkpoint=resume_from_checkpoint,
    )


def test_fresh_run_adds_timestamp_when_output_dir_matches_task(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "runs" / "classification")
    resolved = resolve_output_dir(cfg)

    assert resolved.parent == (tmp_path / "runs")
    assert resolved.name.startswith("classification_")
    assert cfg.output_dir == resolved


def test_fresh_run_keeps_custom_output_dir(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "runs" / "my_experiment")
    resolved = resolve_output_dir(cfg)

    assert resolved == (tmp_path / "runs" / "my_experiment")
    assert cfg.output_dir == resolved


def test_resume_uses_checkpoint_parent_run_dir(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "runs" / "classification_20260305_120000" / "checkpoints" / "latest.pt"
    cfg = _cfg(
        output_dir=tmp_path / "runs" / "classification",
        resume_from_checkpoint=checkpoint_path,
    )
    resolved = resolve_output_dir(cfg)

    assert resolved == checkpoint_path.parent.parent
    assert cfg.output_dir == resolved
