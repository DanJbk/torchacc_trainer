from typing import Any

import optuna
from pytorch_accelerated.callbacks import TrainerCallback

from .utils import current_epoch


class OptunaTrialCallback(TrainerCallback):
    """
    Reports trial metrics to Optuna and optionally prunes.
    """

    def __init__(
        self,
        trial: optuna.trial.Trial,
        metric_name: str = "model_eval_loss_epoch",
        enable_pruning: bool = True,
    ) -> None:
        super().__init__()
        metric_name = metric_name.strip()
        if not metric_name:
            raise ValueError("metric_name must not be empty")

        self.trial = trial
        self.metric_name = metric_name
        self.enable_pruning = bool(enable_pruning)
        self._reported_steps: set[int] = set()
        self._missing_metric_warned = False

    def _to_float(self, value: Any) -> float:
        if hasattr(value, "item") and callable(value.item):
            value = value.item()
        return float(value)

    def _resolve_metric_value(self, trainer) -> float | None:
        run_history = getattr(trainer, "run_history", None)
        if run_history is not None and hasattr(run_history, "get_latest_metric"):
            try:
                return self._to_float(run_history.get_latest_metric(self.metric_name))
            except (TypeError, ValueError):
                pass

        epoch_eval_metrics = getattr(trainer, "epoch_eval_metrics", {})
        if isinstance(epoch_eval_metrics, dict) and self.metric_name in epoch_eval_metrics:
            try:
                return self._to_float(epoch_eval_metrics[self.metric_name])
            except (TypeError, ValueError):
                return None

        if self.metric_name == "latest_model_eval_loss":
            latest_eval_loss = getattr(trainer, "latest_model_eval_loss", None)
            if latest_eval_loss is not None:
                try:
                    return self._to_float(latest_eval_loss)
                except (TypeError, ValueError):
                    return None

        if self.metric_name == "latest_ema_eval_loss":
            latest_eval_loss = getattr(trainer, "latest_ema_eval_loss", None)
            if latest_eval_loss is not None:
                try:
                    return self._to_float(latest_eval_loss)
                except (TypeError, ValueError):
                    return None

        return None

    def on_eval_epoch_end(self, trainer, **kwargs):
        step = int(current_epoch(trainer))
        if step in self._reported_steps:
            return

        metric_value = self._resolve_metric_value(trainer)
        if metric_value is None:
            if not self._missing_metric_warned:
                trainer.print(
                    f"optuna_callback: metric '{self.metric_name}' not found; skipping report."
                )
                self._missing_metric_warned = True
            return

        self.trial.report(metric_value, step=step)
        self._reported_steps.add(step)

        if self.enable_pruning and self.trial.should_prune():
            trainer.print(
                f"optuna_callback: pruning at epoch {step} "
                f"with {self.metric_name}={metric_value:.6f}"
            )
            trainer._interrupted_phase = "eval"
            trainer.callback_handler.call_event("on_keyboard_interrupt", trainer)
            raise optuna.TrialPruned(
                f"Pruned at epoch {step} with {self.metric_name}={metric_value:.6f}"
            )
