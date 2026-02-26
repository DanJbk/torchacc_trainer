from typing import Any

from pytorch_accelerated.callbacks import TrainerCallback

from ml_training_lib.metrics import ClassificationMetrics, DiffusionMetrics, SegmentationMetrics
from ml_training_lib.state import StatefulComponent


def _update_run_history(trainer, prefix: str, metrics: dict) -> None:
    for key, value in metrics.items():
        trainer.run_history.update_metric(f"{prefix}_{key}", float(value))


class ClassificationMetricsCallback(TrainerCallback, StatefulComponent):
    def __init__(self) -> None:
        super().__init__()
        self.metrics = ClassificationMetrics()

    def on_train_epoch_start(self, trainer, **kwargs):
        self.metrics.reset_train()

    def on_eval_epoch_start(self, trainer, **kwargs):
        self.metrics.reset_eval()

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        _, targets = batch
        logits = batch_output["model_outputs"]
        loss = float(batch_output["loss"].detach().item())
        self.metrics.update_train(loss, logits.detach(), targets.detach())
        trainer.running_train_metrics = self.metrics.train.snapshot()

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        _, targets = batch
        logits = batch_output["model_outputs"]
        loss = float(batch_output["loss"].detach().item())
        self.metrics.update_eval(loss, logits.detach(), targets.detach())
        trainer.running_eval_metrics = self.metrics.eval.snapshot()

    def on_train_epoch_end(self, trainer, **kwargs):
        trainer.epoch_train_metrics = self.metrics.train.snapshot()
        trainer.latest_train_loss = trainer.epoch_train_metrics.get("loss", 0.0)
        _update_run_history(trainer, "train", trainer.epoch_train_metrics)

    def on_eval_epoch_end(self, trainer, **kwargs):
        trainer.epoch_eval_metrics = self.metrics.eval.snapshot()
        trainer.latest_eval_loss = trainer.epoch_eval_metrics.get("loss", 0.0)
        _update_run_history(trainer, "eval", trainer.epoch_eval_metrics)

    def state_dict(self) -> dict[str, Any]:
        return {"metrics": self.metrics.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.metrics.load_state_dict(state.get("metrics", {}))


class SegmentationMetricsCallback(TrainerCallback, StatefulComponent):
    def __init__(self, threshold: float = 0.5) -> None:
        super().__init__()
        self.metrics = SegmentationMetrics(threshold=threshold)

    def on_train_epoch_start(self, trainer, **kwargs):
        self.metrics.reset_train()

    def on_eval_epoch_start(self, trainer, **kwargs):
        self.metrics.reset_eval()

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        _, targets = batch
        logits = batch_output["model_outputs"]
        loss = float(batch_output["loss"].detach().item())
        self.metrics.update_train(loss, logits.detach(), targets.detach())
        trainer.running_train_metrics = self.metrics.train.snapshot()

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        _, targets = batch
        logits = batch_output["model_outputs"]
        loss = float(batch_output["loss"].detach().item())
        self.metrics.update_eval(loss, logits.detach(), targets.detach())
        trainer.running_eval_metrics = self.metrics.eval.snapshot()

    def on_train_epoch_end(self, trainer, **kwargs):
        trainer.epoch_train_metrics = self.metrics.train.snapshot()
        trainer.latest_train_loss = trainer.epoch_train_metrics.get("loss", 0.0)
        _update_run_history(trainer, "train", trainer.epoch_train_metrics)

    def on_eval_epoch_end(self, trainer, **kwargs):
        trainer.epoch_eval_metrics = self.metrics.eval.snapshot()
        trainer.latest_eval_loss = trainer.epoch_eval_metrics.get("loss", 0.0)
        _update_run_history(trainer, "eval", trainer.epoch_eval_metrics)

    def state_dict(self) -> dict[str, Any]:
        return {"metrics": self.metrics.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.metrics.load_state_dict(state.get("metrics", {}))


class DiffusionMetricsCallback(TrainerCallback, StatefulComponent):
    def __init__(self) -> None:
        super().__init__()
        self.metrics = DiffusionMetrics()

    def on_train_epoch_start(self, trainer, **kwargs):
        self.metrics.reset_train()

    def on_eval_epoch_start(self, trainer, **kwargs):
        self.metrics.reset_eval()

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        loss = float(batch_output["loss"].detach().item())
        pred_noise = batch_output["pred_noise"].detach()
        true_noise = batch_output["true_noise"].detach()
        self.metrics.update_train(loss, pred_noise, true_noise)
        trainer.running_train_metrics = self.metrics.train.snapshot()

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        loss = float(batch_output["loss"].detach().item())
        pred_noise = batch_output["pred_noise"].detach()
        true_noise = batch_output["true_noise"].detach()
        self.metrics.update_eval(loss, pred_noise, true_noise)
        trainer.running_eval_metrics = self.metrics.eval.snapshot()

    def on_train_epoch_end(self, trainer, **kwargs):
        trainer.epoch_train_metrics = self.metrics.train.snapshot()
        trainer.latest_train_loss = trainer.epoch_train_metrics.get("loss", 0.0)
        _update_run_history(trainer, "train", trainer.epoch_train_metrics)

    def on_eval_epoch_end(self, trainer, **kwargs):
        trainer.epoch_eval_metrics = self.metrics.eval.snapshot()
        trainer.latest_eval_loss = trainer.epoch_eval_metrics.get("loss", 0.0)
        _update_run_history(trainer, "eval", trainer.epoch_eval_metrics)

    def state_dict(self) -> dict[str, Any]:
        return {"metrics": self.metrics.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.metrics.load_state_dict(state.get("metrics", {}))
