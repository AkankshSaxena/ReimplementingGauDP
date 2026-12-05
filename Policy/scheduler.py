import math
import torch
from torch import nn
from .config import diffusion_steps


class DiffusionScheduler(nn.Module):
    def __init__(self):
        super().__init__()
        t = torch.linspace(0, diffusion_steps, diffusion_steps + 1) / diffusion_steps
        cumulative = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(0.0001, 0.999)
        alpha = 1 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])
        posterior_var = beta * (1 - alpha_bar_prev) / (1 - alpha_bar)
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("posterior_var", posterior_var)

    def add_noise(self, action, noise, k):
        a = self.alpha_bar[k].view(-1, 1, 1)
        return a.sqrt() * action + (1 - a).sqrt() * noise
