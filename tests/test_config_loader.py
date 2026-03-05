from pathlib import Path
import textwrap

import pytest

from ml_training_lib.config import load_configs


def _write_toml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def test_load_configs_resolves_paths_and_parses_warmup(tmp_path: Path) -> None:
    train_path = tmp_path / "configs" / "training" / "classification.toml"
    model_path = tmp_path / "configs" / "models" / "classification_model.toml"

    _write_toml(
        model_path,
        """
        task = "classification"
        model_name = "simple_cnn"

        [params]
        num_classes = 10
        """,
    )
    _write_toml(
        train_path,
        """
        task = "classification"
        model_config_path = "../models/classification_model.toml"
        output_dir = "../../runs/classification"
        num_epochs = 3
        warmup_epochs = 1
        warmup_start_factor = 0.2
        task_callbacks = ["METRICS_CLASSIFICATION", "train_health"]
        """,
    )

    training_cfg, model_cfg, training_raw, model_raw = load_configs(str(train_path))

    assert training_cfg.model_config_path == model_path.resolve()
    assert training_cfg.output_dir == (tmp_path / "runs" / "classification").resolve()
    assert training_cfg.warmup_epochs == 1
    assert training_cfg.warmup_start_factor == 0.2
    assert training_cfg.task_callbacks == ("metrics_classification", "train_health")

    assert model_cfg.task == "classification"
    assert training_raw["task"] == "classification"
    assert model_raw["model_name"] == "simple_cnn"


def test_load_configs_uses_warmup_defaults(tmp_path: Path) -> None:
    train_path = tmp_path / "classification.toml"
    model_path = tmp_path / "classification_model.toml"

    _write_toml(
        model_path,
        """
        task = "classification"
        model_name = "simple_cnn"
        """,
    )
    _write_toml(
        train_path,
        """
        task = "classification"
        model_config_path = "./classification_model.toml"
        output_dir = "./runs"
        """,
    )

    training_cfg, _, _, _ = load_configs(str(train_path))

    assert training_cfg.warmup_epochs == 0
    assert training_cfg.warmup_start_factor == 0.1
    assert training_cfg.evaluate_model_every_n_epochs == 1
    assert training_cfg.evaluate_ema_model_every_n_epochs == 2


def test_load_configs_raises_on_task_mismatch(tmp_path: Path) -> None:
    train_path = tmp_path / "segmentation.toml"
    model_path = tmp_path / "diffusion_model.toml"

    _write_toml(
        model_path,
        """
        task = "diffusion"
        model_name = "simple_denoiser"
        """,
    )
    _write_toml(
        train_path,
        """
        task = "segmentation"
        model_config_path = "./diffusion_model.toml"
        output_dir = "./runs"
        """,
    )

    with pytest.raises(ValueError, match="Task mismatch"):
        load_configs(str(train_path))


def test_load_configs_raises_on_deprecated_ema_eval_key(tmp_path: Path) -> None:
    train_path = tmp_path / "classification.toml"
    model_path = tmp_path / "classification_model.toml"

    _write_toml(
        model_path,
        """
        task = "classification"
        model_name = "simple_cnn"
        """,
    )
    _write_toml(
        train_path,
        """
        task = "classification"
        model_config_path = "./classification_model.toml"
        output_dir = "./runs"
        ema_evaluate_during_training = true
        """,
    )

    with pytest.raises(ValueError, match="no longer supported"):
        load_configs(str(train_path))


def test_load_configs_raises_on_negative_eval_cadence(tmp_path: Path) -> None:
    train_path = tmp_path / "classification.toml"
    model_path = tmp_path / "classification_model.toml"

    _write_toml(
        model_path,
        """
        task = "classification"
        model_name = "simple_cnn"
        """,
    )
    _write_toml(
        train_path,
        """
        task = "classification"
        model_config_path = "./classification_model.toml"
        output_dir = "./runs"
        evaluate_model_every_n_epochs = -1
        """,
    )

    with pytest.raises(ValueError, match="must be >= 0"):
        load_configs(str(train_path))
