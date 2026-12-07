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
import einops
import time


CAMS = ["head_camera_agent0", "head_camera_agent1"]
PAIR_CAMS = ["head_camera_agent0", "head_camera_agent1"]
SH_C0 = 1.0 / (2.0 * np.sqrt(np.pi))


def prep_image(image, idx):
    h,w = image.size
    arr = np.array(image,copy=True)
    tensor = torch.from_numpy(arr).to(dtype=torch.float32) / 255.0
    tensor = (tensor - 0.5) / 0.5
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    out_h, out_w = tensor.shape[-2], tensor.shape[-1]
    true_shape = torch.tensor([[out_h, out_w]], dtype=torch.int64)

    return {
        "img": tensor,
        "original_img": tensor.clone(),
        "true_shape": true_shape,
        "idx": idx,
        "instance": str(idx),
    }

def get_reconstructed_scene(outdir, model, device, silent, image_size, ios_mode, filelist):

    imgs =  [
        prep_image(filelist[0],0),
        prep_image(filelist[1],1)
    ]

    for img in imgs:
        img["img"] = img["img"].to(device)
        if "original_img" in img and torch.is_tensor(img["original_img"]):
            img["original_img"] = img["original_img"].to(device)
        if "true_shape" in img:
            if not torch.is_tensor(img["true_shape"]):
                img["true_shape"] = torch.from_numpy(img["true_shape"])
            img["true_shape"] = img["true_shape"].to(device)
   
    with torch.inference_mode():
        output = model(imgs[0], imgs[1])

    pred1, pred2 = output
     
    val = load_ply_points(pred1,pred2, 2048)
    
    return val

def load_ply_points(pred1,pred2, num_points):
    means = torch.stack([pred1["means"], pred2["means_in_other_view"]], dim=1)
    harmonics = torch.stack([pred1["sh"], pred2["sh"]], dim=1)[..., 0]

    xyz = einops.rearrange(means[0], "view h w xyz -> (view h w) xyz").to(torch.float32)
    f_dc = einops.rearrange(harmonics[0], "view h w xyz -> (view h w) xyz").to(torch.float32)
    
    rgb = torch.clamp(0.5 + SH_C0 * f_dc, 0.0, 1.0)

    feats = torch.cat([xyz,rgb],dim=1)

    gen = np.random.default_rng()
    n_total = feats.shape[0]
    if n_total == 0:
        return torch.zeros((num_points, feats.shape[-1]), dtype=torch.float32)
    idx = gen.choice(n_total, size=num_points, replace=(n_total < num_points))
    return feats[idx]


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
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.image_size = 512
            self.num_points = 2048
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
            images = np.stack([np.stack([traj[f"obs/sensor_data/{cam}/rgb"][int(i)] for cam in ["head_camera_agent0", "head_camera_agent1"]]) for i in obs_idx])
        images_np = images
        images_t = torch.from_numpy(images).permute(0, 1, 4, 2, 3)
        sample = {"rgb": images_t, "state": torch.from_numpy(states[obs_idx]), "action": torch.from_numpy(actions[act_idx])}
        #print(self.enable_ply)
        if self.enable_ply:
            #print("entered")
            ply_steps = []
            for step_i, step_images in enumerate(images_np):
                val = ply_file = get_reconstructed_scene(
                    outdir=None,
                    model=self.gds_model,
                    device=self.device,
                    silent=True,
                    image_size=self.image_size,
                    ios_mode=False,
                    filelist=[Image.fromarray(step_images[0]), Image.fromarray(step_images[1])]
                )
                
                ply_steps.append(val)
            sample["pointcloud"] = torch.stack(ply_steps, dim=0) 
        
        return sample

    def get_statistics(self):
        actions = torch.from_numpy(np.concatenate(self.actions, axis=0))
        states = torch.from_numpy(np.concatenate(self.states, axis=0))
        return actions, states
