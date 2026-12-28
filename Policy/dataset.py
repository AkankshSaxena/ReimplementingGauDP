import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import obs_horizon, pred_horizon

from pathlib import Path
import sys
from PIL import Image
from .config import LOCAL_CAMERAS


def sample_pointcloud(views, crop=None):
    pc = []
    for d, K, T in views:
        d = d.squeeze()
        z = d.astype(np.float32) / 1000.0
        v, u = np.indices(z.shape)
        val = np.isfinite(z) & (z > 0)

        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        xyz = np.stack([x, -y, -z], axis=-1)[val]
        xyz = xyz @ T[:3, :3].T + T[:3, 3]
        pc.append(xyz)

    c = np.concatenate(pc, axis=0)
    if crop is not None:
        low, high = np.asarray(crop).reshape(2, 3)
        c = c[((c >= low) & (c <= high)).all(axis=1)]
    if not len(c):
        raise ValueError("No valid depth points in the selected workspace")
    idx = np.random.choice(len(c), 512, replace=len(c) < 512)
    return c[idx].astype(np.float32)

def get_pointcloud(traj, t, crop=None):
    return sample_pointcloud((
        (traj[f"obs/sensor_data/{cam}/depth"][t],
         traj[f"obs/sensor_param/{cam}/intrinsic_cv"][t],
         traj[f"obs/sensor_param/{cam}/cam2world_gl"][t])
        for cam in LOCAL_CAMERAS
    ), crop)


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


#Part of this function was taken from the Splatt3r Demo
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

#Part of this function was used from the Splatt3r Paper
def load_ply_points(pred1,pred2, num_points):
    import einops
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
    def __init__(self, episodes, enable_ply=False, cameras=LOCAL_CAMERAS, xyz=False, crop=None):
        self.cameras = cameras
        self.xyz = xyz
        self.crop = crop
        self.enable_ply = enable_ply
        if enable_ply:
            from huggingface_hub import hf_hub_download
            root = Path(__file__).resolve().parents[1] / "splatt3r"
            for folder in ("src/mast3r_src", "src/mast3r_src/dust3r", "src/pixelsplat_src", "."):
                sys.path.append(str(root / folder))
            import main
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model_name = "brandonsmart/splatt3r_v1.0"
            filename = "epoch=19-step=1200.ckpt"
            weights_path = hf_hub_download(repo_id=model_name, filename=filename)
            model = main.MAST3RGaussians.load_from_checkpoint(weights_path, device)
            model.eval()
            self.gds_model = model
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.image_size = 512
            self.num_points = 2048
        else:
            self.gds_model = None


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
            images = np.stack([np.stack([traj[f"obs/sensor_data/{cam}/rgb"][int(i)] for cam in self.cameras]) for i in obs_idx])
        images_np = images
        images_t = torch.from_numpy(images).permute(0, 1, 4, 2, 3)
        sample = {"rgb": images_t, "state": torch.from_numpy(states[obs_idx]), "action": torch.from_numpy(actions[act_idx])}
        if self.xyz:
            with h5py.File(path, "r") as f:
                points = [get_pointcloud(f[name], int(i), self.crop) for i in obs_idx]
            sample["pointcloud"] = torch.from_numpy(np.stack(points))
        if self.enable_ply:
            ply_steps = []
            for step_i, step_images in enumerate(images_np):
                val = get_reconstructed_scene(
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
