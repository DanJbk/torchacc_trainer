import torch
from typing import Any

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

    def state_dict(self) -> dict[str, Any]:
        return {
            "train": self.train.state_dict(),
            "eval": self.eval.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.train.load_state_dict(state.get("train", {}))
        self.eval.load_state_dict(state.get("eval", {}))
