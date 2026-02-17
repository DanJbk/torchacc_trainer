import torch

from .base import SimpleMetricLogger


class DiffusionMetrics:
    def __init__(self) -> None:
        self.train = SimpleMetricLogger()
        self.eval = SimpleMetricLogger()

    def reset_train(self) -> None:
        self.train.reset()

    def reset_eval(self) -> None:
        self.eval.reset()

    def _update(self, logger: SimpleMetricLogger, loss: float, pred_noise: torch.Tensor, true_noise: torch.Tensor) -> None:
        mae = torch.mean(torch.abs(pred_noise - true_noise)).item()
        batch_size = int(pred_noise.shape[0])
        logger.update("loss", float(loss), n=batch_size)
        logger.update("mae", mae, n=batch_size)

    def update_train(self, loss: float, pred_noise: torch.Tensor, true_noise: torch.Tensor) -> None:
        self._update(self.train, loss, pred_noise, true_noise)

    def update_eval(self, loss: float, pred_noise: torch.Tensor, true_noise: torch.Tensor) -> None:
        self._update(self.eval, loss, pred_noise, true_noise)
