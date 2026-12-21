import math
import torch
from torch import nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(embedding_dim * 4, embedding_dim * 4),
        )

    def forward(self, timesteps):
        half_dim = self.embedding_dim // 2
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=timesteps.device) / half_dim
        )
        angles = timesteps[:, None].float() * frequencies[None, :]
        sinusoidal = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return self.mlp(sinusoidal)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip_connection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, features, time_embedding):
        hidden = self.conv1(F.silu(self.norm1(features)))
        hidden = hidden + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip_connection(features)


class UNet(nn.Module):


    def __init__(self, image_channels=1, base_channels=64):
        super().__init__()
        time_dim = base_channels * 4
        self.time_embedding = TimeEmbedding(base_channels)

        self.input_conv = nn.Conv2d(image_channels, base_channels, kernel_size=3, padding=1)


        self.down_block1 = ResidualBlock(base_channels, base_channels, time_dim)
        self.downsample1 = nn.Conv2d(base_channels, base_channels, 3, stride=2, padding=1)
        self.down_block2 = ResidualBlock(base_channels, base_channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(base_channels * 2, base_channels * 2, 3, stride=2, padding=1)


        self.bottleneck = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)


        self.upsample2 = nn.ConvTranspose2d(base_channels * 2, base_channels * 2, 4, stride=2, padding=1)
        self.up_block2 = ResidualBlock(base_channels * 4, base_channels, time_dim)
        self.upsample1 = nn.ConvTranspose2d(base_channels, base_channels, 4, stride=2, padding=1)
        self.up_block1 = ResidualBlock(base_channels * 2, base_channels, time_dim)

        self.output_conv = nn.Conv2d(base_channels, image_channels, kernel_size=3, padding=1)

    def forward(self, noisy_images, timesteps):
        time_embedding = self.time_embedding(timesteps)

        features = self.input_conv(noisy_images)
        skip1 = self.down_block1(features, time_embedding)
        skip2 = self.down_block2(self.downsample1(skip1), time_embedding)
        features = self.bottleneck(self.downsample2(skip2), time_embedding)

        features = self.upsample2(features)
        features = self.up_block2(torch.cat([features, skip2], dim=1), time_embedding)
        features = self.upsample1(features)
        features = self.up_block1(torch.cat([features, skip1], dim=1), time_embedding)

        return self.output_conv(features)
