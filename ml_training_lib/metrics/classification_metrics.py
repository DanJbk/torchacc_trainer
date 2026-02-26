import torch
from typing import Any

from .base import SimpleMetricLogger


class ClassificationMetrics:
    def __init__(self) -> None:
        self.train = SimpleMetricLogger()
        self.eval = SimpleMetricLogger()

    def reset_train(self) -> None:
        self.train.reset()

    def reset_eval(self) -> None:
        self.eval.reset()

    def update_train(self, loss: float, logits: torch.Tensor, targets: torch.Tensor) -> None:
        preds = logits.argmax(dim=-1)
        correct = (preds == targets).sum().item()
        batch_size = int(targets.shape[0])
        self.train.update("loss", float(loss), n=batch_size)
        self.train.update("accuracy", correct / max(batch_size, 1), n=batch_size)

    def update_eval(self, loss: float, logits: torch.Tensor, targets: torch.Tensor) -> None:
        preds = logits.argmax(dim=-1)
        correct = (preds == targets).sum().item()
        batch_size = int(targets.shape[0])
        self.eval.update("loss", float(loss), n=batch_size)
        self.eval.update("accuracy", correct / max(batch_size, 1), n=batch_size)

    def state_dict(self) -> dict[str, Any]:
        return {
            "train": self.train.state_dict(),
            "eval": self.eval.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.train.load_state_dict(state.get("train", {}))
        self.eval.load_state_dict(state.get("eval", {}))
