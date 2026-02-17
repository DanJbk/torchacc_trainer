from typing import Any

from pytorch_accelerated.callbacks import TrainerCallback
from tqdm.auto import tqdm


def _is_local_process_zero(trainer: Any) -> bool:
    run_config = getattr(trainer, "run_config", None)
    return bool(getattr(run_config, "is_local_process_zero", True))


def _current_epoch(trainer: Any) -> int:
    run_history = getattr(trainer, "run_history", None)
    if run_history is None:
        return 1
    return int(getattr(run_history, "current_epoch", 1))


def _total_epochs(trainer: Any) -> int:
    if hasattr(trainer, "total_epochs_target"):
        return int(getattr(trainer, "total_epochs_target"))
    run_config = getattr(trainer, "run_config", None)
    return int(getattr(run_config, "num_epochs", 0))


def _format_metrics(metrics: dict[str, float]) -> dict[str, str]:
    return {k: f"{v:.4f}" for k, v in metrics.items()}


class EpochProgressCallback(TrainerCallback):
    def __init__(self) -> None:
        super().__init__()
        self.train_bar: tqdm | None = None
        self.eval_bar: tqdm | None = None

    def on_train_epoch_start(self, trainer, **kwargs):
        if not _is_local_process_zero(trainer):
            return
        epoch = _current_epoch(trainer)
        total_epochs = _total_epochs(trainer)
        done_before = max(epoch - 1, 0)
        left_before = max(total_epochs - done_before, 0)
        desc = f"Train Epoch {epoch} [{done_before}/{left_before}]"
        self.train_bar = tqdm(total=len(trainer._train_dataloader), desc=desc, leave=True)

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        if self.train_bar is None:
            return
        self.train_bar.update(1)
        running = getattr(trainer, "running_train_metrics", {})
        if running:
            self.train_bar.set_postfix(_format_metrics(running))

    def on_train_epoch_end(self, trainer, **kwargs):
        if self.train_bar is None:
            return
        final_metrics = getattr(trainer, "epoch_train_metrics", {})
        if final_metrics:
            self.train_bar.set_postfix(_format_metrics(final_metrics))
        self.train_bar.close()
        self.train_bar = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        if not _is_local_process_zero(trainer):
            return
        epoch = _current_epoch(trainer)
        total_epochs = _total_epochs(trainer)
        done_before = max(epoch - 1, 0)
        left_before = max(total_epochs - done_before, 0)
        desc = f"Eval Epoch {epoch} [{done_before}/{left_before}]"
        self.eval_bar = tqdm(total=len(trainer._eval_dataloader), desc=desc, leave=True)

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        if self.eval_bar is None:
            return
        self.eval_bar.update(1)
        running = getattr(trainer, "running_eval_metrics", {})
        if running:
            self.eval_bar.set_postfix(_format_metrics(running))

    def on_eval_epoch_end(self, trainer, **kwargs):
        if self.eval_bar is None:
            return
        final_metrics = getattr(trainer, "epoch_eval_metrics", {})
        if final_metrics:
            self.eval_bar.set_postfix(_format_metrics(final_metrics))
        self.eval_bar.close()
        self.eval_bar = None

    def on_training_run_epoch_end(self, trainer, **kwargs):
        if not _is_local_process_zero(trainer):
            return

        epoch = _current_epoch(trainer)
        total_epochs = _total_epochs(trainer)
        done = epoch
        left = max(total_epochs - done, 0)

        train_metrics = getattr(trainer, "epoch_train_metrics", {})
        eval_metrics = getattr(trainer, "epoch_eval_metrics", {})
        print(f"Epoch progress: {done}/{left}")
        if train_metrics:
            print(f"Train final metrics: {_format_metrics(train_metrics)}")
        if eval_metrics:
            print(f"Eval final metrics: {_format_metrics(eval_metrics)}")
