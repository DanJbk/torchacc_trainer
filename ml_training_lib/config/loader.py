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
    warmup_epochs: int = 0
    warmup_start_factor: float = 0.1
    eval_batch_size: int | None = None
    seed: int = 42
    use_ema: bool = False
    ema_decay: float = 0.99
    evaluate_model_every_n_epochs: int = 1
    evaluate_ema_model_every_n_epochs: int = 2
    diffusion_num_timesteps: int = 100
    visualization_num_samples: int = 8
    task_callbacks: tuple[str, ...] = ()
    loss_name: str | None = None
    loss_params: dict[str, Any] = field(default_factory=dict)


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


def _parse_task_callbacks(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("task_callbacks must be a list of strings")

    parsed: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("task_callbacks must contain only strings")
        parsed.append(item.strip().lower())
    return tuple(parsed)


def _parse_loss_params(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("loss_params must be a table/dict")
    return dict(value)


def _parse_loss_name(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("loss_name must be a string")
    parsed = value.strip().lower()
    return parsed or None


def _parse_non_negative_int(value: Any, key: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{key} must be >= 0")
    return parsed


def load_configs(training_config_path: str) -> tuple[TrainingConfig, ModelConfig, dict[str, Any], dict[str, Any]]:
    training_path = Path(training_config_path).resolve()
    training_raw = _read_toml(training_path)

    if "ema_evaluate_during_training" in training_raw:
        raise ValueError(
            "ema_evaluate_during_training is no longer supported. "
            "Use evaluate_model_every_n_epochs and evaluate_ema_model_every_n_epochs instead."
        )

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
        warmup_epochs=int(training_raw.get("warmup_epochs", 0)),
        warmup_start_factor=float(training_raw.get("warmup_start_factor", 0.1)),
        eval_batch_size=(
            int(training_raw["eval_batch_size"])
            if "eval_batch_size" in training_raw
            else None
        ),
        seed=int(training_raw.get("seed", 42)),
        use_ema=bool(training_raw.get("use_ema", False)),
        ema_decay=float(training_raw.get("ema_decay", 0.99)),
        evaluate_model_every_n_epochs=_parse_non_negative_int(
            training_raw.get("evaluate_model_every_n_epochs", 1),
            "evaluate_model_every_n_epochs",
        ),
        evaluate_ema_model_every_n_epochs=_parse_non_negative_int(
            training_raw.get("evaluate_ema_model_every_n_epochs", 2),
            "evaluate_ema_model_every_n_epochs",
        ),
        diffusion_num_timesteps=int(training_raw.get("diffusion_num_timesteps", 100)),
        visualization_num_samples=int(training_raw.get("visualization_num_samples", 8)),
        task_callbacks=_parse_task_callbacks(training_raw.get("task_callbacks")),
        loss_name=_parse_loss_name(training_raw.get("loss_name")),
        loss_params=_parse_loss_params(training_raw.get("loss_params")),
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
