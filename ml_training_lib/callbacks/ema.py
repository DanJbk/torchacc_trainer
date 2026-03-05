from typing import Any

from pytorch_accelerated.callbacks import ModelEmaCallback

from ml_training_lib.state import StatefulComponent


class StatefulModelEmaCallback(ModelEmaCallback, StatefulComponent):
    def __init__(self, *args, evaluate_every_n_epochs: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_ema_state_dict: dict[str, Any] | None = None
        self.evaluate_every_n_epochs = max(int(evaluate_every_n_epochs), 0)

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
        trainer._ema_eval_ran_this_epoch = False

        if self._pending_ema_state_dict is not None:
            self.ema_model.module.load_state_dict(self._pending_ema_state_dict)
            self._pending_ema_state_dict = None

    def on_training_run_epoch_end(self, trainer, **kwargs):
        trainer._ema_eval_ran_this_epoch = False
        model = trainer.model
        run_history = getattr(trainer, "run_history", None)
        previous_prefix = ""
        if run_history is not None:
            previous_prefix = str(getattr(run_history, "metric_name_prefix", ""))

        trainer.model = self.ema_model.module
        try:
            if self.evaluate_every_n_epochs > 0:
                epoch = int(getattr(getattr(trainer, "run_history", None), "current_epoch", 1))
                if epoch % self.evaluate_every_n_epochs == 0:
                    trainer._current_eval_target = "ema"
                    trainer._ema_eval_ran_this_epoch = True
                    if run_history is not None:
                        run_history.set_metric_name_prefix("ema_")
                    trainer._run_eval_epoch(trainer._eval_dataloader)
                    if run_history is not None:
                        run_history.set_metric_name_prefix(previous_prefix)
                    trainer._current_eval_target = None

            super().on_training_run_epoch_end(trainer)
        finally:
            if run_history is not None:
                run_history.set_metric_name_prefix(previous_prefix)
            trainer._current_eval_target = None
            trainer.model = model
