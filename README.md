# ML Training Library (`pytorch-accelerated`)

This repository is a modular training library for:

- `classification`
- `segmentation`
- `diffusion`

It uses [`pytorch-accelerated`](https://pytorch-accelerated.readthedocs.io/) as the training loop backbone and keeps most behavior callback-driven.

## Goals

- Keep task trainers small and focused on forward/loss logic.
- Configure runs from TOML.
- Make extension points explicit (models, losses, callbacks, schedulers).
- Support robust checkpointing and resume.

## Requirements

- Python `>= 3.12`
- Packages in `requirements.txt`

Install:

```bash
pip install -r requirements.txt
```

## Quick Start

Run classification:

```bash
python clss_main.py configs/training/classification_train.toml
```

Run segmentation:

```bash
python seg_main.py configs/training/segmentation_train.toml
```

Run diffusion:

```bash
python diff_main.py configs/training/diffusion_train.toml
```

Fresh runs are auto-versioned to avoid collisions.  
Example: `runs/classification_20260305_142530`

Run Optuna search:

```bash
python optuna_search.py configs/search/classification_optuna_search.toml
```

Note: `seg_main.py` currently loads a hardcoded config path in `seg_main.py`. If you want CLI path behavior, use the existing `parse_args()` lines there.

## How `pytorch-accelerated` Fits This Codebase

The three task trainers subclass `pytorch_accelerated.trainer.Trainer` and implement:

- `calculate_train_batch_loss(...)`
- `calculate_eval_batch_loss(...)`

Everything else (progress display, metrics, visualizations, checkpoint/resume, EMA) is handled through callbacks assembled in `ml_training_lib/trainers/common.py` plus task callbacks from `ml_training_lib/callbacks/factory.py`.

## Training / Evaluation Flow (Adapted)

Adapted from the `pytorch-accelerated` trainer docs:

```python
train_dl = create_train_dataloader()
eval_dl = create_eval_dataloader()
scheduler = create_scheduler()

on_training_run_start()

for epoch in range(num_epochs):
    on_train_epoch_start()
    for batch in train_dl:
        on_train_step_start()
        batch_output = calculate_train_batch_loss(batch)
        on_train_step_end(batch, batch_output)
        backward_step(batch_output["loss"])
        optimizer_step()
        scheduler_step()
        optimizer_zero_grad()
    on_train_epoch_end()

    on_eval_epoch_start()
    for batch in eval_dl:
        on_eval_step_start()
        batch_output = calculate_eval_batch_loss(batch)
        on_eval_step_end(batch, batch_output)
    on_eval_epoch_end()

    on_training_run_epoch_end()

on_training_run_end()
```

Evaluation-only run shape:

```python
eval_dl = create_eval_dataloader()

on_evaluation_run_start()
on_eval_epoch_start()
for batch in eval_dl:
    on_eval_step_start()
    batch_output = calculate_eval_batch_loss(batch)
    on_eval_step_end(batch, batch_output)
on_eval_epoch_end()
on_evaluation_run_end()
```

## Project Layout

`ml_training_lib/config`
- TOML loading, parsing, validation (`TrainingConfig`, `ModelConfig`).

`ml_training_lib/trainers`
- Task trainers and shared setup (seed, optimizer, scheduler, common callbacks).

`ml_training_lib/models`
- Task model definitions + model factory.

`ml_training_lib/losses`
- Loss factory with defaults per task and optional custom loss params.

`ml_training_lib/callbacks`
- Metrics, progress, health, visualization, EMA wrapper, checkpoint/resume, callback factory.

`ml_training_lib/data`
- MNIST dataset builders for all tasks.

`ml_training_lib/search`
- Optuna search config parsing and trial execution.

`ml_training_lib/samplers`
- DDPM sampling used by diffusion visualization callback.

`configs/models`
- Model TOMLs.

`configs/training`
- Training TOMLs.

## Config System

Two TOMLs are used per run:

1. Training config (`configs/training/*.toml`)
2. Model config referenced by `model_config_path`

Core training keys include:

- `task`, `model_config_path`, `output_dir`
- Optimization: `learning_rate`, `weight_decay`
- Schedule: `scheduler_name`, `scheduler_step_size`, `scheduler_gamma`, `warmup_epochs`, `warmup_start_factor`
- Runtime: `num_epochs`, `batch_size`, `eval_batch_size`, `num_workers`, `seed`
- Checkpointing: `checkpoint_every_n_epochs`, `resume_from_checkpoint`
- EMA: `use_ema`, `ema_decay`, `evaluate_model_every_n_epochs`, `evaluate_ema_model_every_n_epochs`
- Task callbacks: `task_callbacks` (string list)
- Loss override: `loss_name`, `loss_params`

Eval metric namespaces are split:
- base model: `model_eval_*`
- EMA model: `ema_eval_*`

Important TOML note:

- Prefer inline loss params:
  - `loss_params = { reduction = "mean" }`
- If you use `[loss_params]` table syntax, put it at the end of the file to avoid accidentally nesting later top-level keys under that table.

Warmup + scheduler example (stepwise):

```toml
scheduler_name = "cosine"       # step_lr | cosine | exponential
scheduler_step_size = 2          # used by step_lr
scheduler_gamma = 0.5            # used by step_lr/exponential
warmup_epochs = 1                # warmup length in epochs (converted to steps)
warmup_start_factor = 0.1        # initial lr multiplier for warmup
```

Notes:

- Warmup is applied per optimizer step, not per epoch.
- Warmup wraps the base scheduler with `LinearLR -> base_scheduler`.
- Set `warmup_epochs = 0` to disable warmup.

## Callback System

Callback composition has two layers:

1. Common callbacks (`ml_training_lib/trainers/common.py`)
   - device setup
   - NaN termination
   - progress printing
   - optional EMA
   - checkpoint save/resume

2. Task callbacks (`ml_training_lib/callbacks/factory.py`)
   - selected from `task_callbacks` strings
   - deterministic ordering via `TASK_CALLBACK_ORDER`
- wildcard (`"*"`) support for task-agnostic callbacks (for example `train_health`)

Current task callback names include:

- `metrics_classification`, `metrics_segmentation`, `metrics_diffusion`
- `metrics_history` (step/epoch metric persistence to `.npz` and `.jsonl`)
- `visualization_classification`, `visualization_segmentation`, `visualization_diffusion` (includes pure-noise DDPM sampling panel)
- `train_health`

`metrics_history` writes to `runs/<task>_.../metrics/`:

- `metrics_history.npz` (`train_steps`, `eval_steps`, `train_epochs`, `eval_epochs`)
- `train_steps.jsonl`, `eval_steps.jsonl`, `train_epochs.jsonl`, `eval_epochs.jsonl`

Optuna trial callback:

- `OptunaTrialCallback` can be injected at runtime as an extra callback (used by `optuna_search.py`).
- It reports the selected metric each eval epoch and can prune trials early.

## Loss System

Losses are built from `ml_training_lib/losses/factory.py`.

Built-in names:

- `cross_entropy`
- `bce_with_logits`
- `mse`
- `l1`
- `smooth_l1`

Defaults:

- classification -> `cross_entropy`
- segmentation -> `bce_with_logits`
- diffusion -> `mse`

Override example:

```toml
loss_name = "cross_entropy"
loss_params = { label_smoothing = 0.1 }
```

## Checkpointing and Resume

Checkpoint callback stores:

- model weights
- optimizer state
- scheduler state
- training and model configs (as dictionaries)
- epoch index
- latest losses and epoch metrics
- git working-tree metadata (`git_branch`, `git_commit`, dirty flag, diff hashes)
- callback component states (`StatefulComponent`)

Run directory policy:

- Fresh run: if `output_dir` basename matches task name (`classification`, `segmentation`, `diffusion`), it is expanded to `<task>_YYYYMMDD_HHMMSS`.
- Resume run: if `resume_from_checkpoint` is set, output directory is inferred from the checkpoint path so resumed artifacts continue in the same run folder.

Files under `runs/<task>/checkpoints`:

- `latest.pt` (every epoch)
- `epoch_<n>.pt` (periodic save)
- `best.pt` (best watched eval metric)

Additional run-root artifacts under `runs/<task>_.../`:

- `code_state.diff` (if unstaged tracked changes exist)
- `code_state_staged.diff` (if staged changes exist)
- `code_state_untracked.txt` (if untracked files exist)

Safety guard:

- If any git artifact payload exceeds 100 MB, training aborts with a clear error.

To re-apply tracked-file diffs later:

- `git apply runs/<task>_.../code_state.diff`
- `git apply runs/<task>_.../code_state_staged.diff`

Resume is done by setting `resume_from_checkpoint` in training TOML.

## Optuna Search

`optuna_search.py` runs hyperparameter search for any task by loading:

1. Base training/model TOMLs (via `training_config_path`)
2. A search-space TOML (`configs/search/*.toml`) with `[[parameters]]`

Each parameter entry can target either:

- `target = "training"` (example path: `learning_rate`)
- `target = "model"` (example path: `params.hidden_channels`)

Supported distributions:

- `float` (`low`, `high`, optional `log`, optional `step`)
- `int` (`low`, `high`, optional `log` or `step`)
- `categorical` (`choices`)

During each trial, `OptunaTrialCallback` is added to the trainer to report/prune based on `metric_name`.

Optuna output layout:

- Search root: `<task>_search_YYYYMMDD_HHMMSS`
- Per trial: `trial_0000`, `trial_0001`, ...

## Task Details

Classification:

- dataset: MNIST `(image, label)`
- model default: `simple_cnn`

Segmentation:

- dataset: MNIST with mask generated as `(image > 0.5)`
- model default: `simple_segnet`

Diffusion:

- dataset: MNIST image only
- model default: `simple_denoiser`
- trainer learns noise prediction (`MSE` by default)
- visualization callback runs DDPM reverse sampling for saved eval examples

## How To Extend

Add a new model:

1. Create model class in `ml_training_lib/models/`.
2. Register it in `ml_training_lib/models/factory.py`.
3. Add model TOML in `configs/models/`.

Add a new loss:

1. Add constructor in `ml_training_lib/losses/factory.py`.
2. Register in `LOSS_BUILDERS`.
3. Set `loss_name` in training TOML.

Add a new callback:

1. Implement callback in `ml_training_lib/callbacks/`.
2. Register constructor in `TASK_CALLBACK_CONSTRUCTORS`.
3. Add its name into `TASK_CALLBACK_ORDER`.
4. Use in TOML `task_callbacks`.

If callback state must be checkpointed:

1. Inherit `StatefulComponent` (`ml_training_lib/state.py`).
2. Implement `state_dict()` and `load_state_dict()`.

## References

- `pytorch-accelerated` Trainer docs: https://pytorch-accelerated.readthedocs.io/en/latest/trainer.html
- `pytorch-accelerated` Callback docs: https://pytorch-accelerated.readthedocs.io/en/latest/callbacks.html
