from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib


@dataclass
class ModelConfig:
    task: str
    model_name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    task: str
    model_config_path: Path
    output_dir: Path
    num_epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    num_workers: int = 2
    checkpoint_every_n_epochs: int = 1
    resume_from_checkpoint: Path | None = None
    scheduler_name: str = "step_lr"
    scheduler_step_size: int = 2
    scheduler_gamma: float = 0.5
    eval_batch_size: int | None = None
    seed: int = 42
    diffusion_num_timesteps: int = 100
    visualization_num_samples: int = 8


REQUIRED_MODEL_FIELDS = ("task", "model_name")
REQUIRED_TRAINING_FIELDS = ("task", "model_config_path", "output_dir")


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _ensure_required(config: dict[str, Any], fields: tuple[str, ...], source: Path) -> None:
    missing = [field for field in fields if field not in config]
    if missing:
        raise ValueError(f"Missing required keys in {source}: {missing}")


def _resolve_optional_path(value: str | None, base_dir: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def load_configs(training_config_path: str) -> tuple[TrainingConfig, ModelConfig, dict[str, Any], dict[str, Any]]:
    training_path = Path(training_config_path).resolve()
    training_raw = _read_toml(training_path)
    _ensure_required(training_raw, REQUIRED_TRAINING_FIELDS, training_path)

    model_config_path = _resolve_path(training_raw["model_config_path"], training_path.parent)
    model_raw = _read_toml(model_config_path)
    _ensure_required(model_raw, REQUIRED_MODEL_FIELDS, model_config_path)

    training_cfg = TrainingConfig(
        task=str(training_raw["task"]).lower(),
        model_config_path=model_config_path,
        output_dir=_resolve_path(training_raw["output_dir"], training_path.parent),
        num_epochs=int(training_raw.get("num_epochs", 5)),
        batch_size=int(training_raw.get("batch_size", 64)),
        learning_rate=float(training_raw.get("learning_rate", 1e-3)),
        weight_decay=float(training_raw.get("weight_decay", 0.0)),
        num_workers=int(training_raw.get("num_workers", 2)),
        checkpoint_every_n_epochs=int(training_raw.get("checkpoint_every_n_epochs", 1)),
        resume_from_checkpoint=_resolve_optional_path(training_raw.get("resume_from_checkpoint"), training_path.parent),
        scheduler_name=str(training_raw.get("scheduler_name", "step_lr")).lower(),
        scheduler_step_size=int(training_raw.get("scheduler_step_size", 2)),
        scheduler_gamma=float(training_raw.get("scheduler_gamma", 0.5)),
        eval_batch_size=(
            int(training_raw["eval_batch_size"])
            if "eval_batch_size" in training_raw
            else None
        ),
        seed=int(training_raw.get("seed", 42)),
        diffusion_num_timesteps=int(training_raw.get("diffusion_num_timesteps", 100)),
        visualization_num_samples=int(training_raw.get("visualization_num_samples", 8)),
    )

    model_cfg = ModelConfig(
        task=str(model_raw["task"]).lower(),
        model_name=str(model_raw["model_name"]).lower(),
        params=dict(model_raw.get("params", {})),
    )

    if training_cfg.task != model_cfg.task:
        raise ValueError(
            f"Task mismatch between training config ({training_cfg.task}) and model config ({model_cfg.task})"
        )

    return training_cfg, model_cfg, training_raw, model_raw
