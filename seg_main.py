import argparse

from ml_training_lib.config import load_configs
from ml_training_lib.trainers import run_segmentation_training


def parse_args():
    parser = argparse.ArgumentParser(description="Launch segmentation training")
    parser.add_argument("training_config_path", type=str, help="Path to training TOML config")
    return parser.parse_args()


def main() -> None:
    # args = parse_args()
    # training_cfg, model_cfg, training_cfg_dict, model_cfg_dict = load_configs(args.training_config_path)
    training_cfg, model_cfg, training_cfg_dict, model_cfg_dict = load_configs("/Users/danielk/Documents/projects_dev/ml_training_repo/configs/training/segmentation_train.toml")

    if training_cfg.task != "segmentation":
        raise ValueError(f"Expected task='segmentation', got '{training_cfg.task}'")

    run_segmentation_training(
        training_cfg=training_cfg,
        model_cfg=model_cfg,
        training_config_dict=training_cfg_dict,
        model_config_dict=model_cfg_dict,
    )


if __name__ == "__main__":
    main()
