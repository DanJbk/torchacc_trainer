from types import SimpleNamespace

import torch

from ml_training_lib.callbacks.metrics import ClassificationMetricsCallback


class DummyRunHistory:
    def __init__(self, metric_name_prefix: str) -> None:
        self.metric_name_prefix = metric_name_prefix
        self.metrics: dict[str, float] = {}

    def update_metric(self, metric_name: str, value: float) -> None:
        self.metrics[f"{self.metric_name_prefix}{metric_name}"] = float(value)


def _run_eval_epoch_with_target(
    callback: ClassificationMetricsCallback,
    target: str,
    metric_prefix: str,
) -> tuple[SimpleNamespace, dict[str, float]]:
    trainer = SimpleNamespace(
        run_history=DummyRunHistory(metric_name_prefix=metric_prefix),
        _current_eval_target=target,
    )
    batch = (torch.rand(4, 1, 28, 28), torch.randint(0, 10, (4,)))
    batch_output = {
        "loss": torch.tensor(0.5),
        "model_outputs": torch.randn(4, 10),
    }

    callback.on_eval_epoch_start(trainer)
    callback.on_eval_step_end(trainer, batch=batch, batch_output=batch_output)
    callback.on_eval_epoch_end(trainer)
    return trainer, dict(trainer.run_history.metrics)


def test_eval_metrics_use_model_and_ema_namespaces_only() -> None:
    callback = ClassificationMetricsCallback()

    model_trainer, model_metrics = _run_eval_epoch_with_target(
        callback=callback,
        target="model",
        metric_prefix="model_",
    )
    ema_trainer, ema_metrics = _run_eval_epoch_with_target(
        callback=callback,
        target="ema",
        metric_prefix="ema_",
    )

    assert "model_eval_loss" in model_metrics
    assert "ema_eval_loss" in ema_metrics
    assert all(not key.startswith("eval_") for key in model_metrics.keys())
    assert all(not key.startswith("eval_") for key in ema_metrics.keys())
    assert getattr(model_trainer, "latest_model_eval_loss", 0.0) > 0.0
    assert getattr(ema_trainer, "latest_ema_eval_loss", 0.0) > 0.0
