import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import obs_horizon, pred_horizon

def get_pointcloud(traj, t):
    pc = []
    for i in ["head_camera_agent0", "head_camera_agent1"]:
        d = traj[f"obs/sensor_data/{i}/depth"][t].squeeze()
        K = traj[f"obs/sensor_param/{i}/intrinsic_cv"][t]
        T = traj[f"obs/sensor_param/{i}/cam2world_gl"][t]
        z = d.astype(np.float32) / 1000.0
        v, u = np.indices(z.shape)
        val = np.isfinite(z) & (z > 0)

        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        xyz = np.stack([x, -y, -z], axis=-1)[val]
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
        pc.append(xyz)

    c = np.concatenate(pc, axis=0)
    idx = np.random.choice(len(c), 512, replace=len(c) < 512)
    return c[idx].astype(np.float32)

class RobotDataset(Dataset):
    def __init__(self, episodes):
        self.samples = []
        self.actions = []
        self.states = []
        self.episodes = episodes

        for ep, (path, name) in enumerate(episodes):
            with h5py.File(path, "r") as f:
                traj = f[name]
                actions = np.concatenate([traj[f"actions/{agent}"][:] for agent in ["panda-0", "panda-1"]], axis=-1).astype(np.float32)
                states = np.concatenate([traj[f"obs/agent/{agent}/{key}"][:] for agent in ["panda-0", "panda-1"] for key in ["qpos", "qvel"]], axis=-1).astype(np.float32)
            self.actions.append(actions)
            self.states.append(states[:len(actions)])
            for t in range(len(actions)):
                self.samples.append((ep, t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ep, t = self.samples[idx]
        path, name = self.episodes[ep]
        actions = self.actions[ep]
        states = self.states[ep]
        length = len(actions)
        obs_idx = np.clip(np.arange(t - obs_horizon + 1, t + 1), 0, length - 1)
        act_idx = np.clip(np.arange(t - obs_horizon + 1, t - obs_horizon + 1 + pred_horizon), 0, length - 1)
        sample = {"state": torch.from_numpy(states[obs_idx]), "action": torch.from_numpy(actions[act_idx])}
        with h5py.File(path, "r") as f:
            traj = f[name]
            images = np.stack([np.stack([traj[f"obs/sensor_data/{cam}/rgb"][int(i)] for cam in ["head_camera_agent0", "head_camera_agent1"]]) for i in obs_idx])
            sample["rgb"] = torch.from_numpy(images).permute(0, 1, 4, 2, 3)
            # #DP3
            # points = np.stack([get_pointcloud(traj, int(i)) for i in obs_idx]) 
            # sample["pointcloud"] = torch.from_numpy(points).float()
        return sample

    def get_statistics(self):
        actions = torch.from_numpy(np.concatenate(self.actions, axis=0))
        states = torch.from_numpy(np.concatenate(self.states, axis=0))
        return actions, states
