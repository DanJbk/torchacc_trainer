import torch
import torch.nn as nn


class SimpleDiffusionDenoiser(nn.Module):
    def __init__(self, hidden_channels: int = 64, max_timesteps: int = 1000) -> None:
        super().__init__()
        self.time_embedding = nn.Embedding(max_timesteps, hidden_channels)
        self.net = nn.Sequential(
            nn.Conv2d(1 + hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        emb = self.time_embedding(timesteps)
        emb = emb[..., None, None].expand(-1, -1, x.shape[-2], x.shape[-1])
        x = torch.cat([x, emb], dim=1)
        return self.net(x)
