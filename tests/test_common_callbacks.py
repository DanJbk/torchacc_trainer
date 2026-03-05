from pathlib import Path

from ml_training_lib.callbacks import EvalCadenceCallback, SaveModelWithMetadataCallback
from ml_training_lib.config import TrainingConfig
from ml_training_lib.trainers.common import build_common_callbacks


def _training_cfg() -> TrainingConfig:
    return TrainingConfig(
        task="classification",
        model_config_path=Path("configs/models/classification_mnist.toml"),
        output_dir=Path("runs/classification"),
    )


def _find_callback(callbacks: tuple[object, ...], callback_type):
    for callback in callbacks:
        if isinstance(callback, callback_type):
            return callback
    raise AssertionError(f"{callback_type.__name__} not found")


def test_build_common_callbacks_selects_model_watch_metric_by_default() -> None:
    training_cfg = _training_cfg()
    callbacks = build_common_callbacks(
        training_cfg=training_cfg,
        training_config_dict={},
        model_config_dict={},
        task_callbacks=(),
    )
    checkpoint_cb = _find_callback(callbacks, SaveModelWithMetadataCallback)
    eval_cadence_cb = _find_callback(callbacks, EvalCadenceCallback)

    assert checkpoint_cb._watch_metric_name == "model_eval_loss_epoch"
    assert eval_cadence_cb.evaluate_model_every_n_epochs == 1


def test_build_common_callbacks_selects_ema_watch_metric_when_model_eval_disabled() -> None:
    training_cfg = _training_cfg()
    training_cfg.use_ema = True
    training_cfg.evaluate_model_every_n_epochs = 0
    training_cfg.evaluate_ema_model_every_n_epochs = 2

    callbacks = build_common_callbacks(
        training_cfg=training_cfg,
        training_config_dict={},
        model_config_dict={},
        task_callbacks=(),
    )
    checkpoint_cb = _find_callback(callbacks, SaveModelWithMetadataCallback)

    assert checkpoint_cb._watch_metric_name == "ema_eval_loss_epoch"


def test_build_common_callbacks_disables_best_watch_when_both_eval_streams_disabled() -> None:
    training_cfg = _training_cfg()
    training_cfg.use_ema = False
    training_cfg.evaluate_model_every_n_epochs = 0
    training_cfg.evaluate_ema_model_every_n_epochs = 0

    callbacks = build_common_callbacks(
        training_cfg=training_cfg,
        training_config_dict={},
        model_config_dict={},
        task_callbacks=(),
    )
    checkpoint_cb = _find_callback(callbacks, SaveModelWithMetadataCallback)

    assert checkpoint_cb._watch_metric_name is None
