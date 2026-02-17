import torch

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
