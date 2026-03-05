from pytorch_accelerated.callbacks import TrainerCallback
from tqdm.auto import tqdm

from .utils import current_epoch, is_local_process_zero, total_epochs as get_total_epochs


def _format_metrics(metrics: dict[str, float]) -> dict[str, str]:
    return {k: _format_metric_value(k, v, running=False) for k, v in metrics.items()}


def _format_running_metrics(metrics: dict[str, float]) -> dict[str, str]:
    return {k: _format_metric_value(k, v, running=True) for k, v in metrics.items()}


def _format_metric_value(name: str, value: float, running: bool) -> str:
    if running and "loss" in name:
        text = f"{value:.8f}".rstrip("0").rstrip(".")
        if len(text) > 9:
            text = f"{text[:8]}~"
        return text
    return f"{value:.4f}"


class EpochProgressCallback(TrainerCallback):
    def __init__(self) -> None:
        super().__init__()
        self.train_bar: tqdm | None = None
        self.eval_bar: tqdm | None = None

    def on_train_epoch_start(self, trainer, **kwargs):
        if not is_local_process_zero(trainer):
            return
        epoch = current_epoch(trainer)
        total_epochs = get_total_epochs(trainer)
        desc = f"Train Epoch {epoch}/{total_epochs}"
        total = len(trainer._train_dataloader)
        initial = max(0, min(int(getattr(trainer, "_current_train_skip_batches", 0)), total))
        self.train_bar = tqdm(total=total, initial=initial, desc=desc, leave=True)

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        if self.train_bar is None:
            return
        self.train_bar.update(1)
        running = getattr(trainer, "running_train_metrics", {})
        if running:
            self.train_bar.set_postfix(_format_running_metrics(running))

    def on_train_epoch_end(self, trainer, **kwargs):
        if self.train_bar is None:
            return
        final_metrics = getattr(trainer, "epoch_train_metrics", {})
        if final_metrics:
            self.train_bar.set_postfix(_format_metrics(final_metrics))
        self.train_bar.close()
        self.train_bar = None

    def on_eval_epoch_start(self, trainer, **kwargs):
        if str(getattr(trainer, "_current_eval_target", "model")).lower() == "ema":
            return
        if not is_local_process_zero(trainer):
            return
        epoch = current_epoch(trainer)
        total_epochs = get_total_epochs(trainer)
        desc = f"Eval Epoch {epoch}/{total_epochs}"
        self.eval_bar = tqdm(total=len(trainer._eval_dataloader), desc=desc, leave=True)

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        if self.eval_bar is None:
            return
        self.eval_bar.update(1)
        running = getattr(trainer, "running_eval_metrics", {})
        if running:
            self.eval_bar.set_postfix(_format_running_metrics(running))

    def on_eval_epoch_end(self, trainer, **kwargs):
        if self.eval_bar is None:
            return
        final_metrics = getattr(trainer, "epoch_eval_metrics", {})
        if final_metrics:
            self.eval_bar.set_postfix(_format_metrics(final_metrics))
        self.eval_bar.close()
        self.eval_bar = None

    def on_training_run_epoch_end(self, trainer, **kwargs):
        if not is_local_process_zero(trainer):
            return

        epoch = current_epoch(trainer)
        total_epochs = get_total_epochs(trainer)
        done = epoch
        trainer.print(f"Epoch progress: {done} / {total_epochs}")
