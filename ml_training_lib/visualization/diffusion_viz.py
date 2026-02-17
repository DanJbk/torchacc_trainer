from pathlib import Path

import matplotlib.pyplot as plt
import torch


def save_diffusion_visualization(
    clean_images: torch.Tensor,
    noisy_images: torch.Tensor,
    denoised_images: torch.Tensor,
    output_path: Path,
    max_samples: int = 4,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(max_samples, clean_images.shape[0])

    fig, axes = plt.subplots(n, 3, figsize=(8, 2.5 * n))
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

    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close(fig)
