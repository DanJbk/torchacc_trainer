from pathlib import Path

import torch

from ml_training_lib.visualization import save_diffusion_visualization


def test_save_diffusion_visualization_with_pure_noise_samples(tmp_path: Path) -> None:
    n = 2
    clean = torch.rand(n, 1, 28, 28)
    noisy = torch.rand(n, 1, 28, 28)
    denoised = torch.rand(n, 1, 28, 28)
    pure_noise = torch.rand(n, 1, 28, 28)
    sampled = torch.rand(n, 1, 28, 28)

    output_path = tmp_path / "diffusion.png"
    save_diffusion_visualization(
        clean_images=clean,
        noisy_images=noisy,
        denoised_images=denoised,
        output_path=output_path,
        max_samples=2,
        pure_noise_images=pure_noise,
        sampled_images=sampled,
    )

    assert output_path.exists()
