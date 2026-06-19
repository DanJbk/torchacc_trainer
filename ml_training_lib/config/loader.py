from pathlib import Path
from typing import Any

import tomllib
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

# TOML-safe value types. Used for the "free-form" parameter blocks (model /
# scheduler / loss kwargs) whose actual shape is owned by whatever class
# consumes them — not by this config loader. We don't hard-type the contents,
# but we do constrain them to plain, serializable values so a typo'd table
# can't silently smuggle in something the downstream constructor can't use.
ParamValue = str | int | float | bool | None | list[Any] | dict[str, Any]
Params = dict[str, ParamValue]


def _lower(value: Any) -> Any:
    return value.lower() if isinstance(value, str) else value


def _resolve_relative(value: Any, info: ValidationInfo) -> Any:
    """Resolve a path-like value relative to base_dir passed in via context."""
    if value is None:
        return None
    base_dir = (info.context or {}).get("base_dir")
    path = Path(value)
    if base_dir is not None and not path.is_absolute():
        path = (Path(base_dir) / path).resolve()
    return path


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str
    model_name: str
    # Free-form: every architecture takes different constructor kwargs, so we
    # track them as an opaque dict and let the model's own __init__ validate them.
    params: Params = Field(default_factory=dict)

    @field_validator("task", "model_name", mode="before")
    @classmethod
    def _normalize(cls, v: Any) -> Any:
        return _lower(v)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    # Free-form: StepLR wants step_size/gamma, CosineAnnealingLR wants
    # T_max/eta_min, OneCycleLR wants max_lr/total_steps/..., etc. Rather than
    # hardcode one scheduler's signature, we track whatever was provided and
    # let the scheduler's own constructor validate it.
    scheduler_params: Params = Field(default_factory=dict)

    warmup_epochs: int = 0
    warmup_start_factor: float = 0.1

    eval_batch_size: int | None = None
    seed: int = 42
    use_ema: bool = False
    ema_decay: float = 0.99
    evaluate_model_every_n_epochs: NonNegativeInt = 1
    evaluate_ema_model_every_n_epochs: NonNegativeInt = 2
    diffusion_num_timesteps: int = 100
    visualization_num_samples: int = 8
    task_callbacks: tuple[str, ...] = ()

    loss_name: str | None = None
    loss_params: Params = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_keys(cls, data: Any) -> Any:
        if isinstance(data, dict) and "ema_evaluate_during_training" in data:
            raise ValueError(
                "ema_evaluate_during_training is no longer supported. "
                "Use evaluate_model_every_n_epochs and evaluate_ema_model_every_n_epochs instead."
            )
        return data

    @field_validator("task", "scheduler_name", "loss_name", mode="before")
    @classmethod
    def _normalize(cls, v: Any) -> Any:
        return _lower(v)

    @field_validator("task_callbacks", mode="before")
    @classmethod
    def _normalize_callbacks(cls, v: Any) -> Any:
        if v is None:
            return ()
        if not isinstance(v, (list, tuple)):
            raise ValueError("task_callbacks must be a list of strings")
        return tuple(str(item).strip().lower() for item in v)

    @field_validator("model_config_path", "output_dir", "resume_from_checkpoint", mode="before")
    @classmethod
    def _resolve(cls, v: Any, info: ValidationInfo) -> Any:
        return _resolve_relative(v, info)


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_configs(training_config_path: str) -> tuple[TrainingConfig, ModelConfig, dict[str, Any], dict[str, Any]]:
    training_path = Path(training_config_path).resolve()
    training_raw = _read_toml(training_path)

    training_cfg = TrainingConfig.model_validate(
        training_raw, context={"base_dir": training_path.parent}
    )

    model_raw = _read_toml(training_cfg.model_config_path)
    model_cfg = ModelConfig.model_validate(model_raw)

    if training_cfg.task != model_cfg.task:
        raise ValueError(
            f"Task mismatch between training config ({training_cfg.task}) and model config ({model_cfg.task})"
        )

    return training_cfg, model_cfg, training_raw, model_raw