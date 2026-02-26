import torch
from typing import Any

from .base import SimpleMetricLogger


class SegmentationMetrics:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.train = SimpleMetricLogger()
        self.eval = SimpleMetricLogger()

    def reset_train(self) -> None:
        self.train.reset()

    def reset_eval(self) -> None:
        self.eval.reset()

    def _update(self, logger: SimpleMetricLogger, loss: float, logits: torch.Tensor, targets: torch.Tensor) -> None:
        probs = torch.sigmoid(logits)
        preds = (probs > self.threshold).float()
        targets_bin = (targets > self.threshold).float()

        intersection = (preds * targets_bin).sum().item()
        union = ((preds + targets_bin) > 0).float().sum().item()
        correct_pixels = (preds == targets_bin).float().sum().item()
        total_pixels = float(targets_bin.numel())

        iou = intersection / max(union, 1.0)
        pixel_acc = correct_pixels / max(total_pixels, 1.0)

        batch_size = int(targets.shape[0])
        logger.update("loss", float(loss), n=batch_size)
        logger.update("iou", iou, n=batch_size)
        logger.update("pixel_accuracy", pixel_acc, n=batch_size)

    def update_train(self, loss: float, logits: torch.Tensor, targets: torch.Tensor) -> None:
        self._update(self.train, loss, logits, targets)

    def update_eval(self, loss: float, logits: torch.Tensor, targets: torch.Tensor) -> None:
        self._update(self.eval, loss, logits, targets)

    def state_dict(self) -> dict[str, Any]:
        return {
            "threshold": float(self.threshold),
            "train": self.train.state_dict(),
            "eval": self.eval.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.threshold = float(state.get("threshold", self.threshold))
        self.train.load_state_dict(state.get("train", {}))
        self.eval.load_state_dict(state.get("eval", {}))
