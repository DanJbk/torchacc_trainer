from typing import Any

from pytorch_accelerated.callbacks import ModelEmaCallback

from ml_training_lib.state import StatefulComponent


class StatefulModelEmaCallback(ModelEmaCallback, StatefulComponent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_ema_state_dict: dict[str, Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "best_metric": self.best_metric,
            "best_metric_epoch": self.best_metric_epoch,
        }

        if self.ema_model is not None and hasattr(self.ema_model, "module"):
            state["ema_model_state_dict"] = self.ema_model.module.state_dict()

        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best_metric = state.get("best_metric", self.best_metric)
        self.best_metric_epoch = state.get("best_metric_epoch", self.best_metric_epoch)

        ema_state_dict = state.get("ema_model_state_dict")
        if ema_state_dict is None:
            return

        if self.ema_model is None or not hasattr(self.ema_model, "module"):
            self._pending_ema_state_dict = dict(ema_state_dict)
            return

        self.ema_model.module.load_state_dict(ema_state_dict)

    def on_training_run_start(self, trainer, **kwargs):
        super().on_training_run_start(trainer, **kwargs)

        if self._pending_ema_state_dict is not None:
            self.ema_model.module.load_state_dict(self._pending_ema_state_dict)
            self._pending_ema_state_dict = None
