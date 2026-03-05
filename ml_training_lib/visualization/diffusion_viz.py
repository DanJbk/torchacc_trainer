from pathlib import Path

import matplotlib.pyplot as plt
import torch


def save_diffusion_visualization(
    clean_images: torch.Tensor,
    noisy_images: torch.Tensor,
    denoised_images: torch.Tensor,
    output_path: Path,
    max_samples: int = 4,
    pure_noise_images: torch.Tensor | None = None,
    sampled_images: torch.Tensor | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(max_samples, clean_images.shape[0])
    include_pure_samples = pure_noise_images is not None and sampled_images is not None

    num_cols = 5 if include_pure_samples else 3
    fig, axes = plt.subplots(n, num_cols, figsize=(3 * num_cols, 2.5 * n))
    if n == 1:
        axes = [axes]

    for idx in range(n):
        row = axes[idx]
        row[0].imshow(clean_images[idx, 0].detach().cpu().numpy(), cmap="gray")
        row[0].set_title("Ground Truth")
        row[0].axis("off")

        row[1].imshow(noisy_images[idx, 0].detach().cpu().numpy(), cmap="gray")
        row[1].set_title("Noisy (T)")
        row[1].axis("off")

        row[2].imshow(denoised_images[idx, 0].detach().cpu().numpy(), cmap="gray")
        row[2].set_title("Denoised (0)")
        row[2].axis("off")

        if include_pure_samples:
            row[3].imshow(pure_noise_images[idx, 0].detach().cpu().numpy(), cmap="gray")
            row[3].set_title("Pure Noise (T)")
            row[3].axis("off")

            row[4].imshow(sampled_images[idx, 0].detach().cpu().numpy(), cmap="gray")
            row[4].set_title("Sample (0)")
            row[4].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close(fig)
