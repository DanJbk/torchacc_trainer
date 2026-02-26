import torch
from tqdm.auto import tqdm

@torch.no_grad()
def sample_ddpm_from_clean(
    model: torch.nn.Module,
    clean_images: torch.Tensor,
    num_timesteps: int,
    alphas_cumprod: torch.Tensor,
    alphas_cumprod_prev: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create x_T from clean images and run full reverse denoising from T -> 0.
    Returns the starting noisy images and final denoised outputs.
    """
    device = clean_images.device
    alpha_bar = alphas_cumprod.to(device)
    alpha_bar_prev = alphas_cumprod_prev.to(device)

    t_start = num_timesteps - 1
    start_noise = torch.randn_like(clean_images)
    start_alpha_bar = alpha_bar[t_start]
    x_t = torch.sqrt(start_alpha_bar) * clean_images + torch.sqrt(1.0 - start_alpha_bar) * start_noise
    noisy_start = x_t.clone()

    for t in tqdm(range(t_start, -1, -1), desc="DDPM Sampling", leave=False):
        t_batch = torch.full(
            (x_t.shape[0],),
            t,
            device=device,
            dtype=torch.long,
        )

        pred_noise = model(x_t, t_batch)
        a_bar_t = alpha_bar[t]
        a_bar_prev = alpha_bar_prev[t]

        x0_pred = (x_t - torch.sqrt(1.0 - a_bar_t) * pred_noise) / torch.sqrt(a_bar_t)
        x_t = torch.sqrt(a_bar_prev) * x0_pred + torch.sqrt(1.0 - a_bar_prev) * pred_noise

    return noisy_start, x_t.clamp(0.0, 1.0)
