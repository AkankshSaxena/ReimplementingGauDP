from diffusers import DDPMScheduler, DDIMScheduler
from .config import diffusion_steps

def DiffusionScheduler(method="ddpm", trained_betas=None):
    scheduler = DDPMScheduler if method == "ddpm" else DDIMScheduler
    return scheduler(
        num_train_timesteps=diffusion_steps,
        beta_schedule="squaredcos_cap_v2",
        trained_betas=trained_betas,
    )
