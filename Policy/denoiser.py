import math
import torch
from torch import nn
from .config import action_dim, cond_dim, time_dim


class TimeEmbedding(nn.Module):
    def forward(self, k):
        half = time_dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=k.device) / (half - 1))
        x = k.float()[:, None] * frequencies[None, :]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class ConditionalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, conditioning_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.condition = nn.Linear(conditioning_dim, 2 * out_ch)
        self.activation = nn.SiLU()
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = self.activation(self.norm1(self.conv1(x)))
        scale, bias = self.condition(cond).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None]) + bias[:, :, None]
        h = self.activation(self.norm2(self.conv2(h)))
        return h + self.residual(x)


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_encoder = nn.Sequential(
            TimeEmbedding(),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim)
        )
        conditioning_dim = cond_dim + time_dim
        self.enc1 = ConditionalBlock(action_dim, 128, conditioning_dim)
        self.down = nn.Conv1d(128, 256, 4, stride=2, padding=1)
        self.enc2 = ConditionalBlock(256, 256, conditioning_dim)
        self.middle = ConditionalBlock(256, 256, conditioning_dim)
        self.up = nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1)
        self.dec1 = ConditionalBlock(256, 128, conditioning_dim)
        self.output = nn.Conv1d(128, action_dim, 1)

    def forward(self, x, k, obs_features):
        time_features = self.time_encoder(k)
        cond = torch.cat([obs_features, time_features], dim=-1)
        x = x.transpose(1, 2)
        skip = self.enc1(x, cond)
        h = self.down(skip)
        h = self.enc2(h, cond)
        h = self.middle(h, cond)
        h = self.up(h)
        h = torch.cat([h, skip], dim=1)
        h = self.dec1(h, cond)
        return self.output(h).transpose(1, 2)
