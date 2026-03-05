import argparse

from ml_training_lib.search import run_optuna_search


def parse_args():
    parser = argparse.ArgumentParser(description="Run Optuna hyperparameter search")
    parser.add_argument("search_config_path", type=str, help="Path to optuna search TOML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    study = run_optuna_search(args.search_config_path)

    print(f"Optuna search complete: {len(study.trials)} trials")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best value: {study.best_value}")
    print(f"Best params: {study.best_trial.params}")


if __name__ == "__main__":
    main()
