from collections import deque
import sys
from pathlib import Path
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Policy.config import (GLOBAL_CAMERA, LOCAL_CAMERAS,
                           action_dim, action_horizon, obs_horizon)
from Policy.dataset import sample_pointcloud
from Policy.policy import DiffusionPolicy

agents = ("panda-0", "panda-1")


def single_observation(value, ndim):
    value = torch.as_tensor(value)
    if value.ndim == ndim + 1 and value.shape[0] == 1:
        return value[0]
    if value.ndim != ndim:
        raise ValueError(f"Expected a single observation with {ndim} dimensions, got {value.shape}")
    return value


class PolicyInference:
    def __init__(self, checkpoint, device, method="ddpm", steps=20, workspace_crop=False):
        self.device = torch.device(device)
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        weights = data["model"]
        point_weights = weights.get("encoder.point_encoder.0.weight")
        if point_weights is not None and point_weights.shape[1] != 3:
            raise ValueError(
                f"{checkpoint} expects {point_weights.shape[1]} channels per point. "
                "Evaluation supports DP2 RGB and DP3 XYZ. GauDP requires Gaussian features."
            )
        rgb_only = point_weights is None
        metadata = data.get("observation_config", {})
        legacy_cameras = (*LOCAL_CAMERAS, GLOBAL_CAMERA) if rgb_only else LOCAL_CAMERAS
        self.cameras = tuple(metadata.get("cameras", legacy_cameras))
        image_size = metadata.get("image_size", 96 if rgb_only else None)
        self.workspace_crop = metadata.get("workspace_crop")
        if workspace_crop:
            if rgb_only:
                raise ValueError("Workspace cropping requires an XYZ checkpoint")
            if self.workspace_crop is None:
                self.workspace_crop = workspace_crop
        self.obs_mode = "rgb" if rgb_only else "rgb+depth"

        # Keep the schedule used by older checkpoints with a custom scheduler.
        betas = weights.pop("scheduler.beta", None)
        self.trained_betas = betas.numpy() if betas is not None else None
        for key in ("scheduler.alpha", "scheduler.alpha_bar", "scheduler.posterior_var"):
            weights.pop(key, None)

        self.model = DiffusionPolicy(rgb_only, len(self.cameras), image_size)
        self.model.load_state_dict(weights)
        self.model.to(self.device).eval()
        self.method = method
        self.steps = steps
        self.history = deque(maxlen=obs_horizon)

    def observe(self, obs):
        sensor_data = obs["sensor_data"]
        rgb = torch.stack([
            single_observation(sensor_data[cam]["rgb"], 3) for cam in self.cameras
        ]).permute(0, 3, 1, 2)
        state = torch.cat([
            single_observation(obs["agent"][agent][key], 1)
            for agent in agents for key in ("qpos", "qvel")
        ]).float()

        if rgb.shape[1] != 3 or state.numel() != 36:
            raise ValueError(f"Unexpected observation shapes: {rgb.shape}, {state.shape}")

        frame = {"rgb": rgb, "state": state}
        if self.obs_mode == "rgb+depth":
            params = obs["sensor_param"]
            points = sample_pointcloud((
                (
                    single_observation(sensor_data[cam]["depth"], 3).cpu().numpy(),
                    single_observation(params[cam]["intrinsic_cv"], 2).cpu().numpy(),
                    single_observation(params[cam]["cam2world_gl"], 2).cpu().numpy(),
                )
                for cam in LOCAL_CAMERAS
            ), self.workspace_crop)
            frame["pointcloud"] = torch.from_numpy(points)
        self.history.append(frame)

    def reset(self, obs):
        self.history.clear()
        for _ in range(obs_horizon):
            self.observe(obs)

    @torch.inference_mode()
    def predict(self):
        if len(self.history) != obs_horizon:
            raise RuntimeError("Reset observation history first")
        obs = {
            key: torch.stack([frame[key] for frame in self.history]).unsqueeze(0).to(self.device)
            for key in self.history[0]
        }
        actions = self.model.predict_action(
            obs, method=self.method, steps=self.steps, trained_betas=self.trained_betas
        )
        if actions.shape != (1, action_horizon, action_dim) or not torch.isfinite(actions).all():
            raise RuntimeError("Invalid policy actions")
        return actions[0].cpu().numpy()

    def split_action(self, action):
        return {agent: part.astype(np.float32) for agent, part in zip(agents, np.split(action, len(agents)))}
