from pathlib import Path
from types import SimpleNamespace

from pytorch_accelerated.callbacks import TrainerCallback

from ml_training_lib.callbacks.checkpoint import (
    SaveModelWithMetadataCallback,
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
        latest_eval_loss=0.87,
        epoch_train_metrics={"loss": 1.23, "accuracy": 0.4},
        epoch_eval_metrics={"loss": 0.87, "accuracy": 0.5},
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
    assert metadata["latest_eval_loss"] == 0.87
    assert metadata["interrupted_phase"] == "train"
    assert metadata["train_batches_completed_in_epoch"] == 9
    assert metadata["training_config"] == {"task": "classification"}
    assert metadata["model_config"] == {"model_name": "simple_cnn"}
    assert metadata["component_states"] == {"callback::DummyStatefulCallback": {"value": 13}}
