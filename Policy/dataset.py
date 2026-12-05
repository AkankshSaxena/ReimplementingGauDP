import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import obs_horizon, pred_horizon

from huggingface_hub import hf_hub_download
import sys
sys.path.append('splatt3r/src/mast3r_src')
sys.path.append('splatt3r/src/mast3r_src/dust3r')
sys.path.append('splatt3r/src/pixelsplat_src')
sys.path.append('splatt3r/')
from dust3r.utils.image import load_images
from mast3r.utils.misc import hash_md5
import main
import utils.export as export
import os
import tempfile
from pathlib import Path
from PIL import Image
from plyfile import PlyData


CAMS = ["head_camera_agent0", "head_camera_agent1", "head_camera_global"]
PAIR_CAMS = ["head_camera_agent0", "head_camera_agent1"]
SH_C0 = 1.0 / (2.0 * np.sqrt(np.pi))


def get_reconstructed_scene(outdir, model, device, silent, image_size, ios_mode, filelist):

    assert len(filelist) == 1 or len(filelist) == 2, "Please provide one or two images"
    if ios_mode:
        filelist = [f[0] for f in filelist]
    if len(filelist) == 1:
        filelist = [filelist[0], filelist[0]]
    imgs = load_images(filelist, size=image_size, verbose=not silent)

    for img in imgs:
        img['img'] = img['img'].to(device)
        img['original_img'] = img['original_img'].to(device)
        img['true_shape'] = torch.from_numpy(img['true_shape'])

    output = model(imgs[0], imgs[1])

    pred1, pred2 = output
    plyfile = os.path.join(outdir, 'gaussians.ply')
    export.save_as_ply(pred1, pred2, plyfile)

    return plyfile

def load_ply_points(ply, num_points):
    plydata = PlyData.read(ply)
    vertex = plydata["vertex"]

    xyz = np.stack([vertex['x'], vertex['y'], vertex['z']], axis =1).astype(np.float32)
    SH_C0 = 1.0 / (2.0 * np.sqrt(np.pi))
    f_dc = np.stack(
        [vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]],
        axis=-1).astype(np.float32)
    
    rgb = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0)

    feats = np.concatenate([xyz,rgb],axis=1)

    gen = np.random.default_rng()
    n_total = feats.shape[0]
    if n_total == 0:
        return torch.zeros((num_points, feats.shape[-1]), dtype=torch.float32)
    idx = gen.choice(n_total, size=num_points, replace=(n_total < num_points))
    return torch.from_numpy(feats[idx])


class RobotDataset(Dataset):
    def __init__(self, episodes, enable_ply):
        self.enable_ply = enable_ply
        if enable_ply:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model_name = "brandonsmart/splatt3r_v1.0"
            filename = "epoch=19-step=1200.ckpt"
            weights_path = hf_hub_download(repo_id=model_name, filename=filename)
            model = main.MAST3RGaussians.load_from_checkpoint(weights_path, device)
            model.eval()
            self.chkpt_tag = hash_md5(weights_path)
            self.gds_model = model
        else:
            self.gds_model = None
            self.chkpt_tag = None
            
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
        with h5py.File(path, "r") as f:
            traj = f[name]
            images = np.stack([np.stack([traj[f"obs/sensor_data/{cam}/rgb"][int(i)] for cam in ["head_camera_agent0", "head_camera_agent1", "head_camera_global"]]) for i in obs_idx])
        images = torch.from_numpy(images).permute(0, 1, 4, 2, 3)
        sample = {"rgb": images, "state": torch.from_numpy(states[obs_idx]), "action": torch.from_numpy(actions[act_idx])}
        print(self.enable_ply)
        if self.enable_ply:
            print("entered")
            ply_steps = []
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                for step_i in obs_idx:
                    step_i = int(step_i)
                    cam_pts = []
                    for cam in PAIR_CAMS:
                        img_path = tmp_path / f"{cam}.png"
                        cam_outdir = tmp_path / cam
                        os.makedirs(cam_outdir, exist_ok=True)
                        Image.fromarray(traj[f"obs/sensor_data/{cam}/rgb"][step_i]).save(img_path)
                        ply_file = get_reconstructed_scene(
                            outdir=str(cam_outdir),
                            model=self.gds_model,
                            device=self.device,
                            silent=True,
                            image_size=self.image_size,
                            ios_mode=False,
                            filelist=[str(img_path)],
                        )
                        cam_pts.append(load_ply_points(ply_file, self.num_points))
                    ply_steps.append(torch.stack(cam_pts, dim=0))  # (2, num_points, 6)
            sample["ply"] = torch.stack(ply_steps, dim=0)  # (obs_horizon, 2, num_points, 6)
        
        return sample

    def get_statistics(self):
        actions = torch.from_numpy(np.concatenate(self.actions, axis=0))
        states = torch.from_numpy(np.concatenate(self.states, axis=0))
        return actions, states
