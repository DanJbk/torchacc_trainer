from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import optuna
import tomllib

from ml_training_lib.callbacks import OptunaTrialCallback
from ml_training_lib.config import load_configs
from ml_training_lib.trainers import (
    run_classification_training,
    run_diffusion_training,
    run_segmentation_training,
)


@dataclass
class SearchParameterSpec:
    target: str
    path: str
    distribution: str
    name: str | None = None
    low: float | int | None = None
    high: float | int | None = None
    step: float | int | None = None
    log: bool = False
    choices: list[Any] = field(default_factory=list)


@dataclass
class OptunaSearchConfig:
    training_config_path: Path
    parameters: tuple[SearchParameterSpec, ...]
    n_trials: int = 20
    direction: str = "minimize"
    metric_name: str = "model_eval_loss_epoch"
    enable_pruning: bool = True
    study_name: str | None = None
    storage: str | None = None
    sampler: str = "tpe"
    seed: int | None = None
    n_jobs: int = 1
    timeout_seconds: int | None = None


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _parse_parameter(raw: dict[str, Any], index: int) -> SearchParameterSpec:
    target = str(raw.get("target", "")).strip().lower()
    path = str(raw.get("path", "")).strip()
    distribution = str(raw.get("distribution", "")).strip().lower()
    name_value = raw.get("name")
    name = str(name_value).strip() if isinstance(name_value, str) else None

    if target not in {"training", "model"}:
        raise ValueError(f"parameters[{index}].target must be 'training' or 'model'")
    if not path:
        raise ValueError(f"parameters[{index}].path must not be empty")
    if distribution not in {"float", "int", "categorical"}:
        raise ValueError(
            f"parameters[{index}].distribution must be one of: float, int, categorical"
        )

    choices = raw.get("choices", [])
    if distribution == "categorical":
        if not isinstance(choices, list) or len(choices) == 0:
            raise ValueError(f"parameters[{index}].choices must be a non-empty list")

    if distribution in {"float", "int"}:
        if "low" not in raw or "high" not in raw:
            raise ValueError(
                f"parameters[{index}] with distribution '{distribution}' requires 'low' and 'high'"
            )

    if distribution == "int" and bool(raw.get("log", False)) and raw.get("step") is not None:
        raise ValueError(f"parameters[{index}] cannot set both step and log for int distribution")

    return SearchParameterSpec(
        target=target,
        path=path,
        distribution=distribution,
        name=name,
        low=raw.get("low"),
        high=raw.get("high"),
        step=raw.get("step"),
        log=bool(raw.get("log", False)),
        choices=list(choices) if isinstance(choices, list) else [],
    )


def load_optuna_search_config(search_config_path: str) -> OptunaSearchConfig:
    config_path = Path(search_config_path).resolve()
    raw = _read_toml(config_path)

    if "training_config_path" not in raw:
        raise ValueError(f"Missing required key in {config_path}: ['training_config_path']")
    if "parameters" not in raw:
        raise ValueError(f"Missing required key in {config_path}: ['parameters']")
    if not isinstance(raw["parameters"], list) or len(raw["parameters"]) == 0:
        raise ValueError("`parameters` must be a non-empty array of tables")

    params = tuple(
        _parse_parameter(param_raw, index=i)
        for i, param_raw in enumerate(raw["parameters"])
    )

    direction = str(raw.get("direction", "minimize")).strip().lower()
    if direction not in {"minimize", "maximize"}:
        raise ValueError("direction must be either 'minimize' or 'maximize'")

    sampler = str(raw.get("sampler", "tpe")).strip().lower()
    if sampler not in {"tpe", "random"}:
        raise ValueError("sampler must be either 'tpe' or 'random'")

    metric_name = str(raw.get("metric_name", "model_eval_loss_epoch")).strip()
    if not metric_name:
        raise ValueError("metric_name must not be empty")

    return OptunaSearchConfig(
        training_config_path=_resolve_path(str(raw["training_config_path"]), config_path.parent),
        parameters=params,
        n_trials=max(int(raw.get("n_trials", 20)), 1),
        direction=direction,
        metric_name=metric_name,
        enable_pruning=bool(raw.get("enable_pruning", True)),
        study_name=raw.get("study_name"),
        storage=raw.get("storage"),
        sampler=sampler,
        seed=int(raw["seed"]) if "seed" in raw else None,
        n_jobs=max(int(raw.get("n_jobs", 1)), 1),
        timeout_seconds=(
            int(raw["timeout_seconds"])
            if "timeout_seconds" in raw and raw["timeout_seconds"] is not None
            else None
        ),
    )


def _set_dotted_value(root: Any, dotted_path: str, value: Any) -> None:
    parts = [part for part in dotted_path.split(".") if part]
    if not parts:
        raise ValueError("dotted_path must not be empty")

    current = root
    for part in parts[:-1]:
        if isinstance(current, dict):
            if part not in current or current[part] is None:
                current[part] = {}
            current = current[part]
            continue

        if not hasattr(current, part):
            raise KeyError(f"Path '{dotted_path}' is invalid, missing attribute '{part}'")
        current = getattr(current, part)

    leaf = parts[-1]
    if isinstance(current, dict):
        current[leaf] = value
        return

    if not hasattr(current, leaf):
        raise KeyError(f"Path '{dotted_path}' is invalid, missing attribute '{leaf}'")
    setattr(current, leaf, value)


def _suggest_parameter(trial: optuna.trial.Trial, spec: SearchParameterSpec) -> Any:
    param_name = spec.name or f"{spec.target}.{spec.path}"

    if spec.distribution == "categorical":
        return trial.suggest_categorical(param_name, spec.choices)

    if spec.distribution == "float":
        kwargs: dict[str, Any] = {"log": spec.log}
        if spec.step is not None:
            kwargs["step"] = float(spec.step)
        return trial.suggest_float(
            param_name,
            float(spec.low),
            float(spec.high),
            **kwargs,
        )

    if spec.distribution == "int":
        kwargs: dict[str, Any] = {"log": spec.log}
        if spec.step is not None:
            kwargs["step"] = int(spec.step)
        return trial.suggest_int(
            param_name,
            int(spec.low),
            int(spec.high),
            **kwargs,
        )

    raise ValueError(f"Unsupported distribution: {spec.distribution}")


def _extract_metric(trainer: Any, metric_name: str) -> float:
    run_history = getattr(trainer, "run_history", None)
    if run_history is not None and hasattr(run_history, "get_latest_metric"):
        try:
            value = run_history.get_latest_metric(metric_name)
            if hasattr(value, "item") and callable(value.item):
                value = value.item()
            return float(value)
        except (TypeError, ValueError):
            pass

    epoch_eval_metrics = getattr(trainer, "epoch_eval_metrics", {})
    if isinstance(epoch_eval_metrics, dict) and metric_name in epoch_eval_metrics:
        return float(epoch_eval_metrics[metric_name])

    if metric_name == "latest_model_eval_loss":
        return float(getattr(trainer, "latest_model_eval_loss"))
    if metric_name == "latest_ema_eval_loss":
        return float(getattr(trainer, "latest_ema_eval_loss"))

    raise RuntimeError(f"Unable to resolve objective metric '{metric_name}' from trainer")


def _create_sampler(sampler_name: str, seed: int | None):
    if sampler_name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed)


def run_optuna_search(search_config_path: str) -> optuna.study.Study:
    search_cfg = load_optuna_search_config(search_config_path)
    base_training_cfg, base_model_cfg, base_training_raw, base_model_raw = load_configs(
        str(search_cfg.training_config_path)
    )

    runner_by_task = {
        "classification": run_classification_training,
        "segmentation": run_segmentation_training,
        "diffusion": run_diffusion_training,
    }

    task = base_training_cfg.task.lower()
    if task not in runner_by_task:
        raise ValueError(f"Unsupported task for optuna search: {base_training_cfg.task}")

    run_training = runner_by_task[task]
    study_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    study_output_dir = Path(base_training_cfg.output_dir).with_name(
        f"{task}_search_{study_timestamp}"
    )
    study_output_dir.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.trial.Trial) -> float:
        training_cfg = deepcopy(base_training_cfg)
        model_cfg = deepcopy(base_model_cfg)
        training_raw = deepcopy(base_training_raw)
        model_raw = deepcopy(base_model_raw)

        for spec in search_cfg.parameters:
            value = _suggest_parameter(trial, spec)
            if spec.target == "training":
                _set_dotted_value(training_cfg, spec.path, value)
                _set_dotted_value(training_raw, spec.path, value)
            elif spec.target == "model":
                _set_dotted_value(model_cfg, spec.path, value)
                _set_dotted_value(model_raw, spec.path, value)
            else:
                raise ValueError(f"Unsupported parameter target: {spec.target}")

        trial_output_dir = study_output_dir / f"trial_{trial.number:04d}"
        training_cfg.output_dir = trial_output_dir
        training_raw["output_dir"] = str(trial_output_dir)

        optuna_callback = OptunaTrialCallback(
            trial=trial,
            metric_name=search_cfg.metric_name,
            enable_pruning=search_cfg.enable_pruning,
        )
        trainer = run_training(
            training_cfg=training_cfg,
            model_cfg=model_cfg,
            training_config_dict=training_raw,
            model_config_dict=model_raw,
            extra_callbacks=(optuna_callback,),
        )
        return _extract_metric(trainer, search_cfg.metric_name)

    study = optuna.create_study(
        direction=search_cfg.direction,
        study_name=search_cfg.study_name,
        storage=search_cfg.storage,
        sampler=_create_sampler(search_cfg.sampler, search_cfg.seed),
        load_if_exists=True,
    )
    study.optimize(
        objective,
        n_trials=search_cfg.n_trials,
        timeout=search_cfg.timeout_seconds,
        n_jobs=search_cfg.n_jobs,
    )
    return study
