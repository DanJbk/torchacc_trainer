from pathlib import Path
from types import SimpleNamespace

from pytorch_accelerated.callbacks import TrainerCallback

from ml_training_lib.callbacks.checkpoint import (
    SaveModelWithMetadataCallback,
    _capture_git_state,
    _collect_component_states,
    _restore_component_states,
)
from ml_training_lib.state import StatefulComponent


class DummyStatefulCallback(TrainerCallback, StatefulComponent):
    def __init__(self, value: int = 0) -> None:
        super().__init__()
        self.value = value

    def state_dict(self) -> dict[str, int]:
        return {"value": self.value}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.value = int(state["value"])


def test_collect_and_restore_stateful_component_states() -> None:
    stateful = DummyStatefulCallback(value=7)
    trainer = SimpleNamespace(
        callback_handler=SimpleNamespace(callbacks=[stateful, object()]),
    )

    states = _collect_component_states(trainer)
    assert states == {"callback::DummyStatefulCallback": {"value": 7}}

    stateful.value = 0
    _restore_component_states(trainer, states)

    assert stateful.value == 7


def test_checkpoint_metadata_contains_component_states() -> None:
    stateful = DummyStatefulCallback(value=13)
    trainer = SimpleNamespace(
        run_history=SimpleNamespace(current_epoch=3),
        latest_train_loss=1.23,
        latest_model_eval_loss=0.87,
        latest_ema_eval_loss=0.66,
        epoch_train_metrics={"loss": 1.23, "accuracy": 0.4},
        epoch_model_eval_metrics={"loss": 0.87, "accuracy": 0.5},
        epoch_ema_eval_metrics={"loss": 0.66, "accuracy": 0.45},
        _interrupted_phase="train",
        _train_batches_completed_in_epoch=9,
        callback_handler=SimpleNamespace(callbacks=[stateful]),
    )

    callback = SaveModelWithMetadataCallback(
        checkpoint_dir=Path("runs/checkpoints"),
        save_every_n_epochs=1,
        training_config_dict={"task": "classification"},
        model_config_dict={"model_name": "simple_cnn"},
    )

    metadata = callback._metadata(trainer)

    assert metadata["epoch"] == 3
    assert metadata["latest_train_loss"] == 1.23
    assert metadata["latest_model_eval_loss"] == 0.87
    assert metadata["latest_ema_eval_loss"] == 0.66
    assert metadata["interrupted_phase"] == "train"
    assert metadata["train_batches_completed_in_epoch"] == 9
    assert metadata["training_config"] == {"task": "classification"}
    assert metadata["model_config"] == {"model_name": "simple_cnn"}
    assert metadata["git_state"] == {}
    assert metadata["component_states"] == {"callback::DummyStatefulCallback": {"value": 13}}


def test_capture_git_state_writes_diff_artifacts(monkeypatch, tmp_path: Path) -> None:
    outputs = {
        ("rev-parse", "--abbrev-ref", "HEAD"): "main\n",
        ("rev-parse", "HEAD"): "abc123\n",
        ("diff", "--binary", "HEAD"): "diff --git a/a b/a\n",
        ("diff", "--cached", "--binary"): "",
        ("ls-files", "--others", "--exclude-standard"): "new_file.py\n",
    }

    def _fake_git_output(_repo_dir: Path, *args: str) -> str | None:
        return outputs.get(args)

    monkeypatch.setattr(
        "ml_training_lib.callbacks.checkpoint._git_output",
        _fake_git_output,
    )

    state = _capture_git_state(
        checkpoint_dir=tmp_path / "checkpoints",
        write_artifacts=True,
        repo_dir=tmp_path,
    )

    assert state["git_branch"] == "main"
    assert state["git_commit"] == "abc123"
    assert state["git_is_dirty"] is True
    assert state["git_untracked_count"] == 1
    assert state["git_head_diff_file"] is not None
    assert state["git_untracked_file"] is not None
    assert Path(state["git_head_diff_file"]).exists()
    assert Path(state["git_untracked_file"]).exists()


def test_capture_git_state_raises_when_artifact_too_large(monkeypatch, tmp_path: Path) -> None:
    outputs = {
        ("rev-parse", "--abbrev-ref", "HEAD"): "main\n",
        ("rev-parse", "HEAD"): "abc123\n",
        ("diff", "--binary", "HEAD"): "x" * 11,
        ("diff", "--cached", "--binary"): "",
        ("ls-files", "--others", "--exclude-standard"): "",
    }

    def _fake_git_output(_repo_dir: Path, *args: str) -> str | None:
        return outputs.get(args)

    monkeypatch.setattr(
        "ml_training_lib.callbacks.checkpoint._git_output",
        _fake_git_output,
    )
    monkeypatch.setattr(
        "ml_training_lib.callbacks.checkpoint.MAX_GIT_ARTIFACT_BYTES",
        10,
    )

    try:
        _capture_git_state(
            checkpoint_dir=tmp_path / "checkpoints",
            write_artifacts=True,
            repo_dir=tmp_path,
        )
    except RuntimeError as exc:
        assert "exceeds limit" in str(exc)
        assert "code_state.diff" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError for oversized git artifact")
