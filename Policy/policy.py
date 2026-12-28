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
    def __init__(self, rgb_only=True, cameras=2, image_size=None, point_dim=3):
        super().__init__()
        self.encoder = ObservationEncoder(rgb_only, cameras, image_size, point_dim)
        self.denoiser = Denoiser()
        self.scheduler = DiffusionScheduler()
        self.action_normalizer = Normalizer(action_dim)
        self.state_normalizer = Normalizer(36)

    def encode(self, obs):
        obs = dict(obs)
        obs["state"] = self.state_normalizer.normalize(obs["state"])
        return self.encoder(obs)

    def compute_loss(self, batch):
        action = self.action_normalizer.normalize(batch["action"])
        k = torch.randint(0, diffusion_steps, (action.shape[0],), device=action.device)
        noise = torch.randn_like(action)
        noisy_action = self.scheduler.add_noise(action, noise, k)
        features = self.encode(batch)
        noise_pred = self.denoiser(noisy_action, k, features)
        return functional.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def predict_action(self, obs, method="ddpm", steps=20, trained_betas=None):
        features = self.encode(obs)
        batch = features.shape[0]
        device = features.device
        x = torch.randn(batch, pred_horizon, action_dim, device=device)

        scheduler = DiffusionScheduler(method, trained_betas)
        scheduler.set_timesteps(diffusion_steps if method == "ddpm" else steps,device=device)

        for k in scheduler.timesteps:
            timestep = torch.full((batch,), int(k), device=device, dtype=torch.long)
            noise_pred = self.denoiser(x, timestep, features)
            x = scheduler.step(noise_pred, k, x).prev_sample

        minimum = self.action_normalizer.minimum
        maximum = self.action_normalizer.maximum
        action = (x.clamp(-1, 1) + 1) / 2 * (maximum - minimum) + minimum
        start = obs_horizon - 1
        return action[:, start:start + action_horizon]
