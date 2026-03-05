from types import SimpleNamespace

import optuna

from ml_training_lib.callbacks.optuna import OptunaTrialCallback


class DummyRunHistory:
    def __init__(self, metrics: dict[str, float], current_epoch: int = 1) -> None:
        self._metrics = metrics
        self.current_epoch = current_epoch

    def get_latest_metric(self, metric_name: str):
        return self._metrics[metric_name]


class DummyTrial:
    def __init__(self, prune: bool = False) -> None:
        self.prune = prune
        self.reports: list[tuple[float, int]] = []

    def report(self, value: float, step: int) -> None:
        self.reports.append((float(value), int(step)))

    def should_prune(self) -> bool:
        return self.prune


def test_optuna_callback_reports_once_per_epoch() -> None:
    trial = DummyTrial(prune=False)
    callback = OptunaTrialCallback(
        trial=trial,
        metric_name="model_eval_loss_epoch",
        enable_pruning=True,
    )
    trainer = SimpleNamespace(
        run_history=DummyRunHistory({"model_eval_loss_epoch": 0.123}, current_epoch=2),
        epoch_eval_metrics={},
        callback_handler=SimpleNamespace(call_event=lambda *args, **kwargs: None),
        print=lambda *args, **kwargs: None,
    )

    callback.on_eval_epoch_end(trainer)
    callback.on_eval_epoch_end(trainer)
    assert trial.reports == [(0.123, 2)]


def test_optuna_callback_prunes_and_triggers_interrupt_event() -> None:
    trial = DummyTrial(prune=True)
    callback_events: list[str] = []
    callback = OptunaTrialCallback(
        trial=trial,
        metric_name="model_eval_loss_epoch",
        enable_pruning=True,
    )
    trainer = SimpleNamespace(
        run_history=DummyRunHistory({"model_eval_loss_epoch": 0.5}, current_epoch=1),
        epoch_eval_metrics={},
        callback_handler=SimpleNamespace(
            call_event=lambda event, _trainer: callback_events.append(event)
        ),
        print=lambda *args, **kwargs: None,
    )

    try:
        callback.on_eval_epoch_end(trainer)
    except optuna.TrialPruned:
        pass
    else:
        raise AssertionError("Expected optuna.TrialPruned")

    assert callback_events == ["on_keyboard_interrupt"]
