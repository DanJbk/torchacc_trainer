from pathlib import Path
import textwrap

from ml_training_lib.config import ModelConfig, TrainingConfig
from ml_training_lib.search.optuna_search import _set_dotted_value, load_optuna_search_config


def _write_toml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def test_load_optuna_search_config_parses_and_resolves_paths(tmp_path: Path) -> None:
    search_path = tmp_path / "configs" / "search" / "classification_search.toml"
    training_path = tmp_path / "configs" / "training" / "classification.toml"
    training_path.parent.mkdir(parents=True, exist_ok=True)
    training_path.write_text("", encoding="utf-8")

    _write_toml(
        search_path,
        """
        training_config_path = "../training/classification.toml"
        n_trials = 7
        direction = "minimize"
        metric_name = "model_eval_loss_epoch"
        enable_pruning = true

        [[parameters]]
        target = "training"
        path = "learning_rate"
        distribution = "float"
        low = 0.0001
        high = 0.01
        log = true

        [[parameters]]
        target = "model"
        path = "params.hidden_channels"
        distribution = "int"
        low = 16
        high = 64
        step = 16
        """,
    )

    cfg = load_optuna_search_config(str(search_path))

    assert cfg.training_config_path == training_path.resolve()
    assert cfg.n_trials == 7
    assert cfg.metric_name == "model_eval_loss_epoch"
    assert len(cfg.parameters) == 2
    assert cfg.parameters[0].target == "training"
    assert cfg.parameters[1].path == "params.hidden_channels"


def test_set_dotted_value_updates_dataclass_and_dict_paths() -> None:
    training_cfg = TrainingConfig(
        task="classification",
        model_config_path=Path("configs/models/classification.toml"),
        output_dir=Path("runs/classification"),
    )
    model_cfg = ModelConfig(
        task="classification",
        model_name="simple_cnn",
        params={"hidden_channels": 32},
    )
    training_raw = {"learning_rate": 1e-3}
    model_raw = {"params": {"hidden_channels": 32}}

    _set_dotted_value(training_cfg, "learning_rate", 5e-4)
    _set_dotted_value(model_cfg, "params.hidden_channels", 64)
    _set_dotted_value(training_raw, "learning_rate", 5e-4)
    _set_dotted_value(model_raw, "params.hidden_channels", 64)

    assert training_cfg.learning_rate == 5e-4
    assert model_cfg.params["hidden_channels"] == 64
    assert training_raw["learning_rate"] == 5e-4
    assert model_raw["params"]["hidden_channels"] == 64
