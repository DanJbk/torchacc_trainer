from pathlib import Path
from typing import Callable

from ml_training_lib.config import TrainingConfig

from .health import TrainHealthCallback
from .metrics import (
    ClassificationMetricsCallback,
    DiffusionMetricsCallback,
    SegmentationMetricsCallback,
)
from .metrics_history import MetricsHistoryCallback
from .visualization import (
    ClassificationVisualizationCallback,
    DiffusionVisualizationCallback,
    SegmentationVisualizationCallback,
)

CallbackBuilder = Callable[[TrainingConfig, Path], object]
CallbackConstructors = dict[str, CallbackBuilder]
ANY_TASK = "*"


def _build_classification_metrics(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return ClassificationMetricsCallback()


def _build_classification_visualization(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return ClassificationVisualizationCallback(
        output_dir=output_dir / "visualizations" / "classification",
        max_samples=training_cfg.visualization_num_samples,
    )


def _build_segmentation_metrics(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return SegmentationMetricsCallback(threshold=0.5)


def _build_segmentation_visualization(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return SegmentationVisualizationCallback(
        output_dir=output_dir / "visualizations" / "segmentation",
        max_samples=max(1, min(training_cfg.visualization_num_samples, 8)),
        threshold=0.5,
    )


def _build_diffusion_metrics(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return DiffusionMetricsCallback()


def _build_diffusion_visualization(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return DiffusionVisualizationCallback(
        output_dir=output_dir / "visualizations" / "diffusion",
        max_samples=max(1, min(training_cfg.visualization_num_samples, 8)),
    )


def _build_train_health(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return TrainHealthCallback()


def _build_metrics_history(training_cfg: TrainingConfig, output_dir: Path) -> object:
    return MetricsHistoryCallback(output_dir=output_dir / "metrics")


TASK_DEFAULT_CALLBACKS: dict[str, tuple[str, ...]] = {
    "classification": (
        "metrics_classification",
        "metrics_history",
        "train_health",
        "visualization_classification",
    ),
    "segmentation": (
        "metrics_segmentation",
        "metrics_history",
        "train_health",
        "visualization_segmentation",
    ),
    "diffusion": (
        "metrics_diffusion",
        "metrics_history",
        "train_health",
        "visualization_diffusion",
    ),
}

TASK_CALLBACK_ORDER: tuple[str, ...] = (
    # Classification metrics (loss/accuracy family)
    "metrics_classification",
    
    # Segmentation metrics (loss/IoU/Dice family)
    "metrics_segmentation",

    # Diffusion metrics (noise prediction quality)
    "metrics_diffusion",

    # Task-agnostic training health diagnostics (lr/step-time/throughput)
    "train_health",

    # Task-agnostic persistence of step/epoch metrics for later plotting
    "metrics_history",

    # Classification sample prediction plots
    "visualization_classification",

    # Segmentation mask-vs-target plots
    "visualization_segmentation",

    # Diffusion denoising visualizations
    "visualization_diffusion",
)

TASK_CALLBACK_CONSTRUCTORS: dict[str, CallbackConstructors] = {
    "metrics_classification": {
        "classification": _build_classification_metrics,
    },
    "metrics_segmentation": {
        "segmentation": _build_segmentation_metrics,
    },
    "metrics_diffusion": {
        "diffusion": _build_diffusion_metrics,
    },
    "train_health": {
        ANY_TASK: _build_train_health,
    },
    "metrics_history": {
        ANY_TASK: _build_metrics_history,
    },
    "visualization_classification": {
        "classification": _build_classification_visualization,
    },
    "visualization_segmentation": {
        "segmentation": _build_segmentation_visualization,
    },
    "visualization_diffusion": {
        "diffusion": _build_diffusion_visualization,
    },
}


def build_task_callbacks(task: str, training_cfg: TrainingConfig, output_dir: Path) -> tuple[object, ...]:
    task_key = task.lower()
    if task_key not in TASK_DEFAULT_CALLBACKS:
        raise ValueError(f"Unsupported task for callbacks: {task}")

    requested_names = (
        training_cfg.task_callbacks
        if training_cfg.task_callbacks
        else TASK_DEFAULT_CALLBACKS[task_key]
    )
    requested = {name.lower() for name in requested_names}
    unknown = sorted(requested.difference(TASK_CALLBACK_CONSTRUCTORS.keys()))
    if unknown:
        raise ValueError(
            f"Unknown task_callbacks: {unknown}. Supported values: {list(TASK_CALLBACK_ORDER)}"
        )

    callbacks: list[object] = []
    for callback_name in TASK_CALLBACK_ORDER:
        if callback_name not in requested:
            continue

        constructors = TASK_CALLBACK_CONSTRUCTORS[callback_name]
        constructor = constructors.get(task_key) or constructors.get(ANY_TASK)
        if constructor is None:
            raise ValueError(
                f"Callback '{callback_name}' is not supported for task '{task_key}'. "
                f"Supported tasks: {sorted(k for k in constructors.keys() if k != ANY_TASK)}"
            )

        callbacks.append(constructor(training_cfg, output_dir))

    return tuple(callbacks)
