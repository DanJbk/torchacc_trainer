import torch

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
