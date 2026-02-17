from pathlib import Path
from typing import Any

import torch
from pytorch_accelerated.callbacks import TrainerCallback


def _is_local_process_zero(trainer: Any) -> bool:
    run_config = getattr(trainer, "run_config", None)
    return bool(getattr(run_config, "is_local_process_zero", True))


def _current_epoch(trainer: Any) -> int:
    run_history = getattr(trainer, "run_history", None)
    if run_history is None:
        return 1
    return int(getattr(run_history, "current_epoch", 1))


def load_training_checkpoint(
    checkpoint_path: Path,
    map_location: str = "cpu",
) -> dict[str, Any]:
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)


class ResumeFromCheckpointCallback(TrainerCallback):
    def __init__(self, checkpoint_path: Path | None, target_total_epochs: int) -> None:
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.target_total_epochs = int(target_total_epochs)

    def on_training_run_start(self, trainer, **kwargs):
        trainer.total_epochs_target = self.target_total_epochs

        if self.checkpoint_path is None:
            return
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {self.checkpoint_path}")

        checkpoint = trainer.load_checkpoint(self.checkpoint_path)
        last_completed_epoch = int(checkpoint.get("epoch", 0))

        # Keep epoch counting consistent with the loaded state.
        if hasattr(trainer.run_history, "_current_epoch"):
            trainer.run_history._current_epoch = last_completed_epoch + 1

        remaining_epochs = max(self.target_total_epochs - last_completed_epoch, 0)
        trainer.run_config.num_epochs = remaining_epochs

        trainer.print(
            f"Resumed from checkpoint {self.checkpoint_path}. "
            f"Completed epochs: {last_completed_epoch}. Remaining epochs: {remaining_epochs}."
        )


class CheckpointCallback(TrainerCallback):
    def __init__(
        self,
        checkpoint_dir: Path,
        save_every_n_epochs: int,
        training_config_dict: dict[str, Any],
        model_config_dict: dict[str, Any],
    ) -> None:
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.save_every_n_epochs = max(save_every_n_epochs, 1)
        self.training_config_dict = dict(training_config_dict)
        self.model_config_dict = dict(model_config_dict)
        self.best_eval_loss = float("inf")

    def on_training_run_start(self, trainer, **kwargs):
        if _is_local_process_zero(trainer):
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _common_checkpoint_state(self, trainer: Any, epoch_idx: int) -> dict[str, Any]:
        return {
            "epoch": int(epoch_idx),
            "latest_train_loss": float(getattr(trainer, "latest_train_loss", 0.0)),
            "latest_eval_loss": float(getattr(trainer, "latest_eval_loss", 0.0)),
            "epoch_train_metrics": dict(getattr(trainer, "epoch_train_metrics", {})),
            "epoch_eval_metrics": dict(getattr(trainer, "epoch_eval_metrics", {})),
            "training_config": self.training_config_dict,
            "model_config": self.model_config_dict,
        }

    def _save(self, trainer: Any, save_path: Path, checkpoint_state: dict[str, Any]) -> None:
        trainer.save_checkpoint(
            save_path=str(save_path),
            checkpoint_kwargs=checkpoint_state,
            save_optimizer=True,
            save_scheduler=True,
            save_per_node=True,
        )

    def on_training_run_epoch_end(self, trainer, **kwargs):
        if not _is_local_process_zero(trainer):
            return

        epoch = _current_epoch(trainer)
        checkpoint_state = self._common_checkpoint_state(trainer, epoch_idx=epoch)

        latest_path = self.checkpoint_dir / "latest.pt"
        self._save(trainer, latest_path, checkpoint_state)

        eval_loss = float(getattr(trainer, "latest_eval_loss", float("inf")))
        if eval_loss < self.best_eval_loss:
            self.best_eval_loss = eval_loss
            best_path = self.checkpoint_dir / "best.pt"
            self._save(trainer, best_path, checkpoint_state)

        if epoch % self.save_every_n_epochs == 0:
            epoch_path = self.checkpoint_dir / f"epoch_{epoch}.pt"
            self._save(trainer, epoch_path, checkpoint_state)
