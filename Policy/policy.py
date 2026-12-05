import torch
from torch import nn
from torch.nn import functional
from .config import action_dim, action_horizon, diffusion_steps, obs_horizon, pred_horizon
from .encoder import ObservationEncoder
from .denoiser import Denoiser
from .scheduler import DiffusionScheduler


class Normalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("minimum", torch.zeros(dim))
        self.register_buffer("maximum", torch.ones(dim))

    def fit(self, data):
        self.minimum.copy_(data.amin(dim=0))
        self.maximum.copy_(data.amax(dim=0))

    def normalize(self, x):
        return 2 * (x - self.minimum) / (self.maximum - self.minimum).clamp(min=1e-6) - 1


class DiffusionPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ObservationEncoder()
        self.denoiser = Denoiser()
        self.scheduler = DiffusionScheduler()
        self.action_normalizer = Normalizer(action_dim)
        self.state_normalizer = Normalizer(36)

    def encode(self, obs):
        encoded = self.encoder({"rgb": obs["rgb"], "state": self.state_normalizer.normalize(obs["state"])})
        if "ply" in obs and obs["ply"] is not None:
            encoded["ply"] = obs["ply"]
        return encoded

    def compute_loss(self, batch):
        action = self.action_normalizer.normalize(batch["action"])
        k = torch.randint(0, diffusion_steps, (action.shape[0],), device=action.device)
        noise = torch.randn_like(action)
        noisy_action = self.scheduler.add_noise(action, noise, k)
        features = self.encode(batch)
        noise_pred = self.denoiser(noisy_action, k, features)
        return functional.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def predict_action(self, obs, method="ddpm", steps=20):
        features = self.encode(obs)
        batch = features.shape[0]
        device = features.device
        x = torch.randn(batch, pred_horizon, action_dim, device=device)

        if method == "ddpm":
            timesteps = range(diffusion_steps - 1, -1, -1)
        else:
            timesteps = torch.linspace(diffusion_steps - 1, 0, steps).long().tolist()

        for k, s in zip(timesteps, [*timesteps[1:], -1]):
            timestep = torch.full((batch,), k, device=device, dtype=torch.long)
            noise_pred = self.denoiser(x, timestep, features)
            alpha_bar = self.scheduler.alpha_bar[k]
            if method == "ddpm":
                x = (x - self.scheduler.beta[k] / (1 - alpha_bar).sqrt() * noise_pred) / self.scheduler.alpha[k].sqrt()
                if k > 0:
                    x = x + self.scheduler.posterior_var[k].sqrt() * torch.randn_like(x)
            else:
                next_alpha_bar = self.scheduler.alpha_bar[s] if s >= 0 else torch.ones_like(alpha_bar)
                x0 = (x - (1 - alpha_bar).sqrt() * noise_pred) / alpha_bar.sqrt()
                x = next_alpha_bar.sqrt() * x0 + (1 - next_alpha_bar).sqrt() * noise_pred

        minimum = self.action_normalizer.minimum
        maximum = self.action_normalizer.maximum
        action = (x.clamp(-1, 1) + 1) / 2 * (maximum - minimum) + minimum
        start = obs_horizon - 1
        return action[:, start:start + action_horizon]
