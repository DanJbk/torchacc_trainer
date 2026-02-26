import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR, LinearLR, SequentialLR, StepLR

from ml_training_lib.trainers.common import _build_scheduler_with_optional_warmup


def _make_optimizer() -> torch.optim.Optimizer:
    model = torch.nn.Linear(4, 2)
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


def test_scheduler_without_warmup_returns_base_scheduler() -> None:
    optimizer = _make_optimizer()

    step = _build_scheduler_with_optional_warmup(
        optimizer=optimizer,
        scheduler_name="step_lr",
        scheduler_step_size_epochs=2,
        scheduler_gamma=0.5,
        num_epochs=5,
        steps_per_epoch=10,
        warmup_epochs=0,
        warmup_start_factor=0.1,
    )
    assert isinstance(step, StepLR)

    cosine = _build_scheduler_with_optional_warmup(
        optimizer=optimizer,
        scheduler_name="cosine",
        scheduler_step_size_epochs=2,
        scheduler_gamma=0.5,
        num_epochs=5,
        steps_per_epoch=10,
        warmup_epochs=0,
        warmup_start_factor=0.1,
    )
    assert isinstance(cosine, CosineAnnealingLR)

    exponential = _build_scheduler_with_optional_warmup(
        optimizer=optimizer,
        scheduler_name="exponential",
        scheduler_step_size_epochs=2,
        scheduler_gamma=0.5,
        num_epochs=5,
        steps_per_epoch=10,
        warmup_epochs=0,
        warmup_start_factor=0.1,
    )
    assert isinstance(exponential, ExponentialLR)


def test_scheduler_with_warmup_wraps_base_scheduler() -> None:
    optimizer = _make_optimizer()

    scheduler = _build_scheduler_with_optional_warmup(
        optimizer=optimizer,
        scheduler_name="step_lr",
        scheduler_step_size_epochs=2,
        scheduler_gamma=0.5,
        num_epochs=4,
        steps_per_epoch=10,
        warmup_epochs=1,
        warmup_start_factor=0.2,
    )

    assert isinstance(scheduler, SequentialLR)
    assert isinstance(scheduler._schedulers[0], LinearLR)
    assert isinstance(scheduler._schedulers[1], StepLR)
    assert list(scheduler._milestones) == [10]


def test_cosine_warmup_adjusts_tmax_after_warmup() -> None:
    optimizer = _make_optimizer()

    scheduler = _build_scheduler_with_optional_warmup(
        optimizer=optimizer,
        scheduler_name="cosine",
        scheduler_step_size_epochs=2,
        scheduler_gamma=0.5,
        num_epochs=4,
        steps_per_epoch=10,
        warmup_epochs=1,
        warmup_start_factor=0.1,
    )

    assert isinstance(scheduler, SequentialLR)
    assert isinstance(scheduler._schedulers[1], CosineAnnealingLR)
    assert scheduler._schedulers[1].T_max == 30


def test_warmup_is_capped_to_total_steps_minus_one() -> None:
    optimizer = _make_optimizer()

    scheduler = _build_scheduler_with_optional_warmup(
        optimizer=optimizer,
        scheduler_name="exponential",
        scheduler_step_size_epochs=2,
        scheduler_gamma=0.5,
        num_epochs=1,
        steps_per_epoch=2,
        warmup_epochs=99,
        warmup_start_factor=0.1,
    )

    assert isinstance(scheduler, SequentialLR)
    assert list(scheduler._milestones) == [1]
