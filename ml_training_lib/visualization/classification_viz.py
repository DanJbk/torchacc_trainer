from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib

import torch

matplotlib.use("Agg")

def save_classification_visualization(
    images: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    output_path: Path,
    max_samples: int = 8,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(max_samples, images.shape[0])

    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.5))
    if n == 1:
        axes = [axes]

    for idx in range(n):
        axes[idx].imshow(images[idx, 0].detach().cpu().numpy(), cmap="gray")
        axes[idx].set_title(f"t={int(targets[idx])}\np={int(predictions[idx])}")
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close(fig)
