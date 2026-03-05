from pytorch_accelerated.callbacks import TrainerCallback

from .utils import current_epoch


class EvalCadenceCallback(TrainerCallback):
    """
    Controls base-model evaluation cadence by toggling trainer.eval_dataset.
    Also sets eval target metadata and run-history prefix for model eval runs.
    """

    def __init__(self, evaluate_model_every_n_epochs: int = 1) -> None:
        super().__init__()
        self.evaluate_model_every_n_epochs = max(int(evaluate_model_every_n_epochs), 0)
        self._base_eval_dataset = None
        self._saved_metric_name_prefix: str | None = None

    def on_training_run_start(self, trainer, **kwargs):
        self._base_eval_dataset = getattr(trainer, "eval_dataset", None)
        trainer._model_eval_ran_this_epoch = False

    def on_train_epoch_end(self, trainer, **kwargs):
        trainer._model_eval_ran_this_epoch = False
        if self._base_eval_dataset is None:
            trainer.eval_dataset = None
            return

        if self.evaluate_model_every_n_epochs == 0:
            trainer.eval_dataset = None
            return

        epoch = current_epoch(trainer)
        should_run_model_eval = epoch % self.evaluate_model_every_n_epochs == 0
        trainer.eval_dataset = self._base_eval_dataset if should_run_model_eval else None

    def on_eval_epoch_start(self, trainer, **kwargs):
        eval_target = getattr(trainer, "_current_eval_target", None)
        if eval_target is None:
            eval_target = "model"
            trainer._current_eval_target = eval_target

        if eval_target != "model":
            return
        trainer._model_eval_ran_this_epoch = True

        run_history = getattr(trainer, "run_history", None)
        if run_history is None:
            return
        self._saved_metric_name_prefix = str(
            getattr(run_history, "metric_name_prefix", "")
        )
        run_history.set_metric_name_prefix("model_")

    def on_eval_epoch_end(self, trainer, **kwargs):
        if getattr(trainer, "_current_eval_target", None) != "model":
            return

        run_history = getattr(trainer, "run_history", None)
        if run_history is not None:
            run_history.set_metric_name_prefix(self._saved_metric_name_prefix or "")
        trainer._current_eval_target = None
        self._saved_metric_name_prefix = None

    def on_training_run_epoch_end(self, trainer, **kwargs):
        if self._base_eval_dataset is not None:
            trainer.eval_dataset = self._base_eval_dataset

    def on_training_run_end(self, trainer, **kwargs):
        if self._base_eval_dataset is not None:
            trainer.eval_dataset = self._base_eval_dataset
