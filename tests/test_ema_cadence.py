from types import SimpleNamespace

from ml_training_lib.callbacks.ema import StatefulModelEmaCallback


class DummyRunHistory:
    def __init__(self, current_epoch: int = 1) -> None:
        self.current_epoch = current_epoch
        self.metric_name_prefix = ""

    def set_metric_name_prefix(self, prefix: str) -> None:
        self.metric_name_prefix = prefix


def _trainer(current_epoch: int = 1):
    events: list[str] = []

    def _run_eval_epoch(_eval_dataloader):
        events.append("eval")

    def _save_checkpoint(**kwargs):
        events.append("save_checkpoint")

    trainer = SimpleNamespace(
        model="base_model",
        _eval_dataloader="eval_dl",
        run_history=DummyRunHistory(current_epoch=current_epoch),
        _run_eval_epoch=_run_eval_epoch,
        save_checkpoint=_save_checkpoint,
    )
    return trainer, events


def test_ema_callback_runs_eval_on_cadence() -> None:
    trainer, events = _trainer(current_epoch=2)
    callback = StatefulModelEmaCallback(
        decay=0.99,
        evaluate_during_training=False,
        evaluate_every_n_epochs=2,
        save_path="ema_model.pt",
    )
    callback.ema_model = SimpleNamespace(module="ema_model")

    callback.on_training_run_epoch_end(trainer)

    assert "eval" in events
    assert "save_checkpoint" in events
    assert trainer.model == "base_model"
    assert trainer.run_history.metric_name_prefix == ""
    assert trainer._current_eval_target is None


def test_ema_callback_skips_eval_when_not_due() -> None:
    trainer, events = _trainer(current_epoch=1)
    callback = StatefulModelEmaCallback(
        decay=0.99,
        evaluate_during_training=False,
        evaluate_every_n_epochs=2,
        save_path="ema_model.pt",
    )
    callback.ema_model = SimpleNamespace(module="ema_model")

    callback.on_training_run_epoch_end(trainer)

    assert events == ["save_checkpoint"]
