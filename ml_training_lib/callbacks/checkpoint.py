from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
from typing import Any

import torch
from pytorch_accelerated.callbacks import SaveBestModelCallback, TrainerCallback

from ml_training_lib.state import StatefulComponent
from .utils import current_epoch, is_local_process_zero

MAX_GIT_ARTIFACT_BYTES = 100 * 1024 * 1024


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_output(repo_dir: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _capture_git_state(
    checkpoint_dir: Path,
    write_artifacts: bool = True,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    root = repo_dir or Path(__file__).resolve().parents[2]

    branch = _git_output(root, "rev-parse", "--abbrev-ref", "HEAD")
    commit = _git_output(root, "rev-parse", "HEAD")
    head_diff = _git_output(root, "diff", "--binary", "HEAD")
    staged_diff = _git_output(root, "diff", "--cached", "--binary")
    untracked = _git_output(root, "ls-files", "--others", "--exclude-standard")

    branch_name = branch.strip() if branch is not None else None
    commit_hash = commit.strip() if commit is not None else None
    head_diff_text = head_diff if head_diff is not None else ""
    staged_diff_text = staged_diff if staged_diff is not None else ""
    untracked_text = untracked if untracked is not None else ""

    artifact_payloads = {
        "code_state.diff": head_diff_text,
        "code_state_staged.diff": staged_diff_text,
        "code_state_untracked.txt": untracked_text,
    }
    oversized_artifacts: list[str] = []
    for artifact_name, payload in artifact_payloads.items():
        size_bytes = len(payload.encode("utf-8"))
        if size_bytes > MAX_GIT_ARTIFACT_BYTES:
            oversized_artifacts.append(
                f"{artifact_name}={size_bytes} bytes"
            )
    if oversized_artifacts:
        raise RuntimeError(
            "Git artifact size exceeds limit of "
            f"{MAX_GIT_ARTIFACT_BYTES} bytes: {', '.join(oversized_artifacts)}"
        )

    head_diff_hash = _sha256_text(head_diff_text)
    staged_diff_hash = _sha256_text(staged_diff_text)
    untracked_hash = _sha256_text(untracked_text)

    has_untracked = bool(untracked_text.strip())
    is_dirty = bool(head_diff_text or staged_diff_text or has_untracked)

    head_diff_path: str | None = None
    staged_diff_path: str | None = None
    untracked_path: str | None = None
    if write_artifacts:
        run_dir = checkpoint_dir.parent
        if head_diff_text:
            path = run_dir / "code_state.diff"
            _write_text(path, head_diff_text)
            head_diff_path = str(path)
        if staged_diff_text:
            path = run_dir / "code_state_staged.diff"
            _write_text(path, staged_diff_text)
            staged_diff_path = str(path)
        if has_untracked:
            path = run_dir / "code_state_untracked.txt"
            _write_text(path, untracked_text)
            untracked_path = str(path)

    return {
        "git_branch": branch_name,
        "git_commit": commit_hash,
        "git_is_dirty": is_dirty,
        "git_diff_head_sha256": head_diff_hash,
        "git_diff_staged_sha256": staged_diff_hash,
        "git_untracked_sha256": untracked_hash,
        "git_untracked_count": len([line for line in untracked_text.splitlines() if line.strip()]),
        "git_head_diff_file": head_diff_path,
        "git_staged_diff_file": staged_diff_path,
        "git_untracked_file": untracked_path,
    }


def _save_checkpoint_file(
    trainer: Any,
    save_path: Path,
    checkpoint_state: dict[str, Any],
    save_optimizer: bool = True,
    save_scheduler: bool = True,
) -> None:
    accelerator = getattr(trainer, "_accelerator", None)
    if accelerator is not None and hasattr(accelerator, "wait_for_everyone"):
        accelerator.wait_for_everyone()

    if not is_local_process_zero(trainer):
        return

    save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "model_state_dict": trainer.get_model().state_dict(),
        **checkpoint_state,
    }

    optimizer = getattr(trainer, "optimizer", None)
    if save_optimizer and optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    scheduler = getattr(trainer, "scheduler", None)
    if save_scheduler and scheduler is not None and hasattr(scheduler, "state_dict"):
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(checkpoint, save_path)


def _discover_stateful_components(trainer: Any) -> dict[str, Any]:
    components: dict[str, Any] = {}

    callback_handler = getattr(trainer, "callback_handler", None)
    callbacks = getattr(callback_handler, "callbacks", []) if callback_handler is not None else []
    for callback in callbacks:
        if isinstance(callback, StatefulComponent):
            components[f"callback::{callback.__class__.__name__}"] = callback

    return components


def _collect_component_states(trainer: Any) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for name, component in _discover_stateful_components(trainer).items():
        states[name] = component.state_dict()
    return states


def _restore_component_states(trainer: Any, component_states: dict[str, dict[str, Any]]) -> None:
    if not component_states:
        return

    components = _discover_stateful_components(trainer)
    for name, state in component_states.items():
        component = components.get(name)
        if component is not None:
            component.load_state_dict(state)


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

        trainer.print("resume_from_checkpoint_callback: Loading checkpoint from", self.checkpoint_path)

        checkpoint = trainer.load_checkpoint(self.checkpoint_path)
        _restore_component_states(trainer, checkpoint.get("component_states", {}))

        trainer.latest_train_loss = float(checkpoint.get("latest_train_loss", 0.0))
        trainer.latest_model_eval_loss = float(checkpoint.get("latest_model_eval_loss", 0.0))
        trainer.latest_ema_eval_loss = float(checkpoint.get("latest_ema_eval_loss", 0.0))
        trainer.epoch_train_metrics = dict(checkpoint.get("epoch_train_metrics", {}))
        trainer.epoch_model_eval_metrics = dict(
            checkpoint.get("epoch_model_eval_metrics", {})
        )
        trainer.epoch_ema_eval_metrics = dict(checkpoint.get("epoch_ema_eval_metrics", {}))
        trainer.epoch_eval_metrics = dict(trainer.epoch_model_eval_metrics)

        checkpoint_epoch = int(checkpoint.get("epoch", 0))
        interrupted_phase = checkpoint.get("interrupted_phase")
        train_batches_completed_in_epoch = int(
            checkpoint.get("train_batches_completed_in_epoch", 0)
        )
        total_train_batches = len(getattr(trainer, "_train_dataloader", []))

        # If all train batches for this epoch were already completed, resume from next epoch.
        if (
            interrupted_phase == "train"
            and total_train_batches > 0
            and train_batches_completed_in_epoch >= total_train_batches
        ):
            interrupted_phase = None

        if interrupted_phase == "train":
            resume_epoch = max(checkpoint_epoch, 1)
            completed_epochs = max(resume_epoch - 1, 0)
            trainer._resume_skip_epoch = resume_epoch
            trainer._resume_skip_train_batches = max(train_batches_completed_in_epoch, 0)
        else:
            resume_epoch = checkpoint_epoch + 1
            completed_epochs = checkpoint_epoch
            trainer._resume_skip_epoch = -1
            trainer._resume_skip_train_batches = 0

        if hasattr(trainer.run_history, "_current_epoch"):
            trainer.run_history._current_epoch = resume_epoch

        remaining_epochs = max(self.target_total_epochs - completed_epochs, 0)
        trainer.run_config = replace(trainer.run_config, num_epochs=remaining_epochs)

        if interrupted_phase == "train":
            trainer.print(
                f"Resumed from checkpoint {self.checkpoint_path}. "
                f"Resuming epoch {resume_epoch} with {trainer._resume_skip_train_batches} "
                f"completed train batches skipped. Remaining epochs: {remaining_epochs}."
            )
        else:
            trainer.print(
                f"Resumed from checkpoint {self.checkpoint_path}. "
                f"Completed epochs: {completed_epochs}. Remaining epochs: {remaining_epochs}."
            )


class SaveModelWithMetadataCallback(SaveBestModelCallback, StatefulComponent):
    def __init__(
        self,
        checkpoint_dir: Path,
        save_every_n_epochs: int,
        training_config_dict: dict[str, Any],
        model_config_dict: dict[str, Any],
        watch_metric: str | None = "model_eval_loss_epoch",
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.save_every_n_epochs = max(int(save_every_n_epochs), 1)
        self.training_config_dict = dict(training_config_dict)
        self.model_config_dict = dict(model_config_dict)
        self.git_state: dict[str, Any] = {}
        self._watch_metric_name = watch_metric
        self._watch_metric_enabled = watch_metric is not None

        super().__init__(
            save_path=str(checkpoint_dir / "best.pt"),
            watch_metric=watch_metric if watch_metric is not None else "__disabled_watch_metric__",
            greater_is_better=False,
            reset_on_train=True,
            save_optimizer=True,
            save_scheduler=True,
            load_saved_checkpoint=False,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_metric": self.best_metric,
            "best_metric_epoch": self.best_metric_epoch,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best_metric = state.get("best_metric", self.best_metric)
        self.best_metric_epoch = state.get("best_metric_epoch", self.best_metric_epoch)

    def on_training_run_start(self, trainer, **kwargs):
        super().on_training_run_start(trainer, **kwargs)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.git_state = _capture_git_state(
            checkpoint_dir=self.checkpoint_dir,
            write_artifacts=is_local_process_zero(trainer),
        )
        trainer.print(f"checkpoint_callback: saving checkpoints to {self.checkpoint_dir}")
        if self.git_state.get("git_is_dirty"):
            trainer.print(
                "checkpoint_callback: working tree is dirty. "
                "Saved code diff artifacts in the run directory."
            )

    def _metadata(self, trainer: Any) -> dict[str, Any]:
        return {
            "epoch": int(current_epoch(trainer)),
            "latest_train_loss": float(getattr(trainer, "latest_train_loss", 0.0)),
            "latest_model_eval_loss": float(
                getattr(trainer, "latest_model_eval_loss", 0.0)
            ),
            "latest_ema_eval_loss": float(getattr(trainer, "latest_ema_eval_loss", 0.0)),
            "epoch_train_metrics": dict(getattr(trainer, "epoch_train_metrics", {})),
            "epoch_model_eval_metrics": dict(
                getattr(trainer, "epoch_model_eval_metrics", {})
            ),
            "epoch_ema_eval_metrics": dict(
                getattr(trainer, "epoch_ema_eval_metrics", {})
            ),
            "interrupted_phase": getattr(trainer, "_interrupted_phase", None),
            "train_batches_completed_in_epoch": int(
                getattr(trainer, "_train_batches_completed_in_epoch", 0)
            ),
            "training_config": self.training_config_dict,
            "model_config": self.model_config_dict,
            "git_state": dict(self.git_state),
            "component_states": _collect_component_states(trainer),
        }

    def _save_latest_and_periodic(self, trainer: Any) -> None:
        epoch = current_epoch(trainer)
        self._save_latest_checkpoint(trainer)
        if epoch % self.save_every_n_epochs == 0:
            checkpoint_state = self._metadata(trainer)
            _save_checkpoint_file(
                trainer=trainer,
                save_path=self.checkpoint_dir / f"epoch_{epoch}.pt",
                checkpoint_state=checkpoint_state,
                save_optimizer=True,
                save_scheduler=True,
            )

    def _save_latest_checkpoint(self, trainer: Any) -> None:
        checkpoint_state = self._metadata(trainer)
        _save_checkpoint_file(
            trainer=trainer,
            save_path=self.checkpoint_dir / "latest.pt",
            checkpoint_state=checkpoint_state,
            save_optimizer=True,
            save_scheduler=True,
        )

    def _save_best_with_metadata(self, trainer: Any) -> None:
        checkpoint_state = self._metadata(trainer)
        checkpoint_state.update(
            {
                "loss": float(self.best_metric),
                "best_metric": float(self.best_metric),
                "best_metric_epoch": int(self.best_metric_epoch),
            }
        )
        if self._watch_metric_name is not None:
            checkpoint_state[str(self._watch_metric_name)] = float(self.best_metric)
        _save_checkpoint_file(
            trainer=trainer,
            save_path=Path(self.save_path),
            checkpoint_state=checkpoint_state,
            save_optimizer=self.save_optimizer,
            save_scheduler=self.save_scheduler,
        )

    def on_training_run_epoch_end(self, trainer, **kwargs):
        self._save_latest_and_periodic(trainer)

        if not self._watch_metric_enabled:
            return
        if self._watch_metric_name == "model_eval_loss_epoch" and not bool(
            getattr(trainer, "_model_eval_ran_this_epoch", False)
        ):
            return
        if self._watch_metric_name == "ema_eval_loss_epoch" and not bool(
            getattr(trainer, "_ema_eval_ran_this_epoch", False)
        ):
            return

        previous_best_metric = self.best_metric
        previous_best_epoch = self.best_metric_epoch
        super().on_training_run_epoch_end(trainer)
        has_new_best = (
            self.best_metric_epoch != previous_best_epoch
            or self.best_metric != previous_best_metric
        )
        if has_new_best:
            self._save_best_with_metadata(trainer)

    def on_keyboard_interrupt(self, trainer, **kwargs):
        trainer.print("checkpoint_callback: KeyboardInterrupt detected, saving latest checkpoint.")
        self._save_latest_checkpoint(trainer)
