import argparse

from ml_training_lib.config import load_configs
from ml_training_lib.trainers import run_classification_training


def parse_args():
    parser = argparse.ArgumentParser(description="Launch classification training")
    parser.add_argument(
        "training_config_path", 
        type=str, 
        help="Path to training TOML config", 
        default=r"C:\Users\User\Documents\home\9. programming\torch_trainer\torchacc_trainer\configs\training\classification_train.toml",
        nargs="?"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    training_cfg, model_cfg, training_cfg_dict, model_cfg_dict = load_configs(args.training_config_path)

    if training_cfg.task != "classification":
        raise ValueError(f"Expected task='classification', got '{training_cfg.task}'")

    run_classification_training(
        training_cfg=training_cfg,
        model_cfg=model_cfg,
        training_config_dict=training_cfg_dict,
        model_config_dict=model_cfg_dict,
    )


if __name__ == "__main__":
    main()
