from time import perf_counter

import torch
from pytorch_accelerated.callbacks import TrainerCallback


def _infer_batch_size(batch, batch_output) -> int:
    if isinstance(batch_output, dict) and "batch_size" in batch_output:
        return int(batch_output["batch_size"])
    if isinstance(batch, torch.Tensor):
        return int(batch.size(0))
    if isinstance(batch, (tuple, list)) and len(batch) > 0 and hasattr(batch[0], "size"):
        return int(batch[0].size(0))
    return 0


def _current_lr(optimizer) -> float:
    if optimizer is None:
        return 0.0
    param_groups = getattr(optimizer, "param_groups", None)
    if not param_groups:
        return 0.0
    return float(param_groups[0].get("lr", 0.0))


def _global_grad_norm(model: torch.nn.Module) -> float | None:
    sq_sum = 0.0
    has_grads = False
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        sq_sum += float(torch.sum(grad * grad).item())
        has_grads = True
    if not has_grads:
        return None
    return sq_sum ** 0.5


def _gpu_memory_mb(trainer) -> float | None:
    device = getattr(trainer, "device", None)
    if not torch.cuda.is_available() or device is None:
        return None
    if getattr(device, "type", None) != "cuda":
        return None
    return float(torch.cuda.memory_allocated(device) / (1024.0 * 1024.0))


class TrainHealthCallback(TrainerCallback):
    def __init__(self) -> None:
        super().__init__()
        self._train_step_start_time: float | None = None
        self._eval_step_start_time: float | None = None
        self._reset_train_accumulators()
        self._reset_eval_accumulators()

    def _reset_train_accumulators(self) -> None:
        self._train_time_s = 0.0
        self._train_steps = 0
        self._train_samples = 0
        self._train_grad_norm_sum = 0.0
        self._train_grad_norm_count = 0

    def _reset_eval_accumulators(self) -> None:
        self._eval_time_s = 0.0
        self._eval_steps = 0
        self._eval_samples = 0

    def _merge_running_metrics(self, trainer, attr_name: str, new_metrics: dict[str, float]) -> None:
        current = getattr(trainer, attr_name, {})
        merged = dict(current) if isinstance(current, dict) else {}
        merged.update(new_metrics)
        setattr(trainer, attr_name, merged)

    def _update_run_history(self, trainer, prefix: str, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            trainer.run_history.update_metric(f"{prefix}_{key}", float(value))

    def _eval_target(self, trainer) -> str:
        target = str(getattr(trainer, "_current_eval_target", "model")).strip().lower()
        return target if target in {"model", "ema"} else "model"

    def on_train_epoch_start(self, trainer, **kwargs):
        self._reset_train_accumulators()

    def on_eval_epoch_start(self, trainer, **kwargs):
        self._reset_eval_accumulators()

    def on_train_step_start(self, trainer, **kwargs):
        self._train_step_start_time = perf_counter()

    def on_eval_step_start(self, trainer, **kwargs):
        self._eval_step_start_time = perf_counter()

    def on_train_step_end(self, trainer, batch, batch_output, **kwargs):
        start_time = self._train_step_start_time
        if start_time is None:
            return

        elapsed_s = max(perf_counter() - start_time, 1e-12)
        batch_size = _infer_batch_size(batch, batch_output)
        grad_norm = _global_grad_norm(trainer.model)
        self._train_time_s += elapsed_s
        self._train_steps += 1
        self._train_samples += batch_size
        if grad_norm is not None:
            self._train_grad_norm_sum += grad_norm
            self._train_grad_norm_count += 1

        running_metrics = {
            "health_lr": _current_lr(getattr(trainer, "optimizer", None)),
            "health_step_ms": elapsed_s * 1000.0,
            "health_samples_per_sec": float(batch_size / elapsed_s),
        }
        if grad_norm is not None:
            running_metrics["health_grad_norm"] = grad_norm
        gpu_mem_mb = _gpu_memory_mb(trainer)
        if gpu_mem_mb is not None:
            running_metrics["health_gpu_mem_mb"] = gpu_mem_mb
        self._merge_running_metrics(trainer, "running_train_metrics", running_metrics)

    def on_eval_step_end(self, trainer, batch, batch_output, **kwargs):
        start_time = self._eval_step_start_time
        if start_time is None:
            return

        elapsed_s = max(perf_counter() - start_time, 1e-12)
        batch_size = _infer_batch_size(batch, batch_output)
        self._eval_time_s += elapsed_s
        self._eval_steps += 1
        self._eval_samples += batch_size

        running_metrics = {
            "health_step_ms": elapsed_s * 1000.0,
            "health_samples_per_sec": float(batch_size / elapsed_s),
        }
        gpu_mem_mb = _gpu_memory_mb(trainer)
        if gpu_mem_mb is not None:
            running_metrics["health_gpu_mem_mb"] = gpu_mem_mb
        self._merge_running_metrics(trainer, "running_eval_metrics", running_metrics)

    def on_train_epoch_end(self, trainer, **kwargs):
        if self._train_steps == 0:
            return

        epoch_metrics = {
            "health_lr": _current_lr(getattr(trainer, "optimizer", None)),
            "health_step_ms": float((self._train_time_s / self._train_steps) * 1000.0),
            "health_samples_per_sec": float(self._train_samples / max(self._train_time_s, 1e-12)),
        }
        if self._train_grad_norm_count > 0:
            epoch_metrics["health_grad_norm"] = float(
                self._train_grad_norm_sum / self._train_grad_norm_count
            )
        gpu_mem_mb = _gpu_memory_mb(trainer)
        if gpu_mem_mb is not None:
            epoch_metrics["health_gpu_mem_mb"] = gpu_mem_mb

        current = getattr(trainer, "epoch_train_metrics", {})
        merged = dict(current) if isinstance(current, dict) else {}
        merged.update(epoch_metrics)
        trainer.epoch_train_metrics = merged
        self._update_run_history(trainer, "train", epoch_metrics)

    def on_eval_epoch_end(self, trainer, **kwargs):
        if self._eval_steps == 0:
            return

        epoch_metrics = {
            "health_step_ms": float((self._eval_time_s / self._eval_steps) * 1000.0),
            "health_samples_per_sec": float(self._eval_samples / max(self._eval_time_s, 1e-12)),
        }
        gpu_mem_mb = _gpu_memory_mb(trainer)
        if gpu_mem_mb is not None:
            epoch_metrics["health_gpu_mem_mb"] = gpu_mem_mb

        current = getattr(trainer, "epoch_eval_metrics", {})
        merged = dict(current) if isinstance(current, dict) else {}
        merged.update(epoch_metrics)
        trainer.epoch_eval_metrics = merged
        if self._eval_target(trainer) == "ema":
            current_target = getattr(trainer, "epoch_ema_eval_metrics", {})
            merged_target = dict(current_target) if isinstance(current_target, dict) else {}
            merged_target.update(epoch_metrics)
            trainer.epoch_ema_eval_metrics = merged_target
        else:
            current_target = getattr(trainer, "epoch_model_eval_metrics", {})
            merged_target = dict(current_target) if isinstance(current_target, dict) else {}
            merged_target.update(epoch_metrics)
            trainer.epoch_model_eval_metrics = merged_target
        self._update_run_history(trainer, "eval", epoch_metrics)
