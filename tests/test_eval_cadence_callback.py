from types import SimpleNamespace

from ml_training_lib.callbacks.eval_cadence import EvalCadenceCallback


class DummyRunHistory:
    def __init__(self, current_epoch: int = 1) -> None:
        self.current_epoch = current_epoch
        self.metric_name_prefix = ""

    def set_metric_name_prefix(self, prefix: str) -> None:
        self.metric_name_prefix = prefix


def _trainer(current_epoch: int = 1):
    return SimpleNamespace(
        eval_dataset=object(),
        run_history=DummyRunHistory(current_epoch=current_epoch),
    )


def test_eval_cadence_skips_and_restores_eval_dataset() -> None:
    trainer = _trainer(current_epoch=1)
    callback = EvalCadenceCallback(evaluate_model_every_n_epochs=2)
    callback.on_training_run_start(trainer)

    callback.on_train_epoch_end(trainer)
    assert trainer.eval_dataset is None

    callback.on_training_run_epoch_end(trainer)
    assert trainer.eval_dataset is callback._base_eval_dataset

    trainer.run_history.current_epoch = 2
    callback.on_train_epoch_end(trainer)
    assert trainer.eval_dataset is callback._base_eval_dataset


def test_eval_cadence_sets_model_target_and_metric_prefix() -> None:
    trainer = _trainer(current_epoch=1)
    callback = EvalCadenceCallback(evaluate_model_every_n_epochs=1)
    callback.on_training_run_start(trainer)

    callback.on_eval_epoch_start(trainer)
    assert trainer._current_eval_target == "model"
    assert trainer.run_history.metric_name_prefix == "model_"

    callback.on_eval_epoch_end(trainer)
    assert trainer._current_eval_target is None
    assert trainer.run_history.metric_name_prefix == ""
