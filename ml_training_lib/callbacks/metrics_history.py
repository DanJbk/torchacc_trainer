from pathlib import Path
import json
from typing import Any

import numpy as np
from pytorch_accelerated.callbacks import TrainerCallback

from .utils import current_epoch, is_local_process_zero


def _to_float_dict(metrics: dict[str, Any]) -> dict[str, float]:
    converted: dict[str, float] = {}
    for key, value in metrics.items():
        converted[str(key)] = float(value)
    return converted


def _to_float_loss(value: Any) -> float:
    if hasattr(value, "detach"):
        return float(value.detach().item())
    return float(value)


class MetricsHistoryCallback(TrainerCallback):
    """
    Persist step-level and epoch-level metrics for train/eval as lightweight files.

    Files written under <run_output_dir>/metrics:
    - metrics_history.npz (NumPy, compressed)
    - train_steps.jsonl
    - eval_steps.jsonl
    - train_epochs.jsonl
    - eval_epochs.jsonl
    """

    def __init__(self, output_dir: Path) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.npz_path = self.output_dir / "metrics_history.npz"
        self.train_steps_path = self.output_dir / "train_steps.jsonl"
        self.eval_steps_path = self.output_dir / "eval_steps.jsonl"
        self.train_epochs_path = self.output_dir / "train_epochs.jsonl"
        self.eval_epochs_path = self.output_dir / "eval_epochs.jsonl"

        self.train_steps: list[dict[str, Any]] = []
        self.eval_steps: list[dict[str, Any]] = []
        self.train_epochs: list[dict[str, Any]] = []
        self.eval_epochs: list[dict[str, Any]] = []

        self._train_step_in_epoch = 0
        self._eval_step_in_epoch = 0

    def on_training_run_start(self, trainer, **kwargs):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing_history()

    def on_train_epoch_start(self, trainer, **kwargs):
        self._train_step_in_epoch = int(getattr(trainer, "_current_train_skip_batches", 0))

    def on_eval_epoch_start(self, trainer, **kwargs):
        self._eval_step_in_epoch = 0

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        self._train_step_in_epoch += 1
        running = dict(getattr(trainer, "running_train_metrics", None) or {})
        if not running and isinstance(batch_output, dict) and "loss" in batch_output:
            running["loss"] = _to_float_loss(batch_output["loss"])
        if not running:
            return
        row = {
            "epoch": int(current_epoch(trainer)),
            "step_in_epoch": int(self._train_step_in_epoch),
            **_to_float_dict(running),
        }
        self.train_steps.append(row)

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        self._eval_step_in_epoch += 1
        running = dict(getattr(trainer, "running_eval_metrics", None) or {})
        if not running and isinstance(batch_output, dict) and "loss" in batch_output:
            running["loss"] = _to_float_loss(batch_output["loss"])
        if not running:
            return
        eval_target = str(getattr(trainer, "_current_eval_target", "model")).lower()
        row = {
            "epoch": int(current_epoch(trainer)),
            "step_in_epoch": int(self._eval_step_in_epoch),
            "eval_target": eval_target,
            **_to_float_dict(running),
        }
        self.eval_steps.append(row)

    def on_train_epoch_end(self, trainer, **kwargs):
        final = dict(getattr(trainer, "epoch_train_metrics", None) or {})
        if not final and hasattr(trainer, "latest_train_loss"):
            final["loss"] = float(getattr(trainer, "latest_train_loss", 0.0))
        if not final:
            return
        self.train_epochs.append(
            {
                "epoch": int(current_epoch(trainer)),
                **_to_float_dict(final),
            }
        )

    def on_eval_epoch_end(self, trainer, **kwargs):
        final = dict(getattr(trainer, "epoch_eval_metrics", None) or {})
        eval_target = str(getattr(trainer, "_current_eval_target", "model")).lower()
        if not final:
            if eval_target == "ema" and hasattr(trainer, "latest_ema_eval_loss"):
                final["loss"] = float(getattr(trainer, "latest_ema_eval_loss", 0.0))
            elif eval_target != "ema" and hasattr(trainer, "latest_model_eval_loss"):
                final["loss"] = float(getattr(trainer, "latest_model_eval_loss", 0.0))
        if not final:
            return
        self.eval_epochs.append(
            {
                "epoch": int(current_epoch(trainer)),
                "eval_target": eval_target,
                **_to_float_dict(final),
            }
        )

    def on_training_run_epoch_end(self, trainer, **kwargs):
        self._flush(trainer)

    def on_training_run_end(self, trainer, **kwargs):
        self._flush(trainer)

    def on_keyboard_interrupt(self, trainer, **kwargs):
        self._flush(trainer)

    def _flush(self, trainer) -> None:
        if not is_local_process_zero(trainer):
            return

        np.savez_compressed(
            self.npz_path,
            train_steps=np.array(self.train_steps, dtype=object),
            eval_steps=np.array(self.eval_steps, dtype=object),
            train_epochs=np.array(self.train_epochs, dtype=object),
            eval_epochs=np.array(self.eval_epochs, dtype=object),
        )
        self._write_jsonl(self.train_steps_path, self.train_steps)
        self._write_jsonl(self.eval_steps_path, self.eval_steps)
        self._write_jsonl(self.train_epochs_path, self.train_epochs)
        self._write_jsonl(self.eval_epochs_path, self.eval_epochs)

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True))
                f.write("\n")

    def _load_existing_history(self) -> None:
        if not self.npz_path.exists():
            return

        try:
            data = np.load(self.npz_path, allow_pickle=True)
        except Exception:
            return

        self.train_steps = self._normalize_rows(data.get("train_steps"))
        self.eval_steps = self._normalize_rows(data.get("eval_steps"))
        self.train_epochs = self._normalize_rows(data.get("train_epochs"))
        self.eval_epochs = self._normalize_rows(data.get("eval_epochs"))

    @staticmethod
    def _normalize_rows(rows: Any) -> list[dict[str, Any]]:
        if rows is None:
            return []
        normalized: list[dict[str, Any]] = []
        for row in rows.tolist():
            if isinstance(row, dict):
                normalized.append(dict(row))
        return normalized
