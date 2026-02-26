from typing import Any


def is_local_process_zero(trainer: Any) -> bool:
    run_config = getattr(trainer, "run_config", None)
    return bool(getattr(run_config, "is_local_process_zero", True))


def current_epoch(trainer: Any) -> int:
    run_history = getattr(trainer, "run_history", None)
    if run_history is None:
        return 1
    return int(getattr(run_history, "current_epoch", 1))


def total_epochs(trainer: Any) -> int:
    if hasattr(trainer, "total_epochs_target"):
        return int(getattr(trainer, "total_epochs_target"))
    run_config = getattr(trainer, "run_config", None)
    return int(getattr(run_config, "num_epochs", 0))
