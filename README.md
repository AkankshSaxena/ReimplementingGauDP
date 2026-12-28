# Understanding and Reimplementing GauDP for Multi-Agent Control

**70% success over 100 seeded Lift Barrier episodes** with local and global RGB views, up from **7%** with local views alone. The GauDP paper reports 72%.

Two robot arms learn to lift a barrier together in RoboFactory. We study how different scene representations (RGB, point clouds, Gaussian features) contribute to collaborative manipulation with diffusion policies.

[YouTube presentation](https://www.youtube.com/watch?v=Ek6ZGkUt9v4) · [Final report](docs/Report.pdf) · [Dataset](Dataset/README.md) · [Train and evaluate](#train-and-evaluate)

| Successful lift | Missed grasp |
|:---:|:---:|
| [![Both arms lift the barrier together](docs/views/success.gif)](docs/views/seed_100000_success.mp4) | [![Both arms rise while the barrier stays on the table](docs/views/failure.gif)](docs/views/seed_100000_failure.mp4) |
| [Watch in 4K · 2 s](docs/views/seed_100000_success.mp4) | [Watch in 4K · 4 s](docs/views/seed_100000_failure.mp4) |

## Results

### Lift Barrier success rates

| Policy | Ours | Paper |
|---|---:|---:|
| DP2 · Local RGB | 7% | 9% |
| DP3 · Adjusted grasp height † | 10% | 31% |
| GauDP · Global camera proxy | **70%** | 72% |

We used RoboFactory’s global RGB camera alongside both local views to approximate GauDP’s shared view. The Splatt3R prototype was evaluated on validation loss only. Our training runs were shorter than those in the paper.

† The DP3 result comes after lowering both grippers by 1.7 cm.

### Validation loss on Lift Barrier

| Policy | Input | Epoch | Val. MSE |
|---|---|---:|---:|
| DP2 | Global + local RGB | 7 | 0.00945 |
| DP2 | Local RGB | 3 | 0.02166 |
| DP3 | Uncropped XYZ | 3 | 0.01907 |
| DP3 | Local RGB + cropped XYZ | 3 | 0.01906 |
| DP3 | Global + local RGB + cropped XYZ | 2 | 0.02205 |
| GauDP | Gaussian-feature prototype | 2 | 0.02200 |

<p align="center">
  <img src="docs/loss.png" width="660" alt="Training and validation loss over the first three epochs for the RGB and point cloud policies">
</p>

## Approach

- **Observation encoder:** shared ResNet-18 (128-D per view), fused with 36-D joint positions and velocities over 3 frames. DP3 adds 512 sampled points from workspace-cropped clouds.
- **Denoiser:** FiLM-conditioned 1D temporal U-Net over an 8 × 16 action space.
- **Sampling:** DDPM (100 steps) and DDIM (20 steps), executing 6 actions before replanning.
- **Gaussian Splatting:** pretrained [Splatt3R](https://github.com/btsmart/splatt3r) for zero-shot reconstruction from two views.

## Gaussian Splatting

Splatt3R reconstructs a shared 3D scene from two RGB images. The reconstructions preserve the most detail where both cameras see the same surfaces.

| First camera | Second camera | Gaussian reconstruction |
|:---:|:---:|:---:|
| ![Chair from the left](docs/figures/chair-left.png) | ![Chair from the right](docs/figures/chair-right.png) | ![Splatt3R reconstruction of the chair and jacket](docs/figures/chair-splat.png) |
| ![First robot camera](docs/views/agent0_47.png) | ![Second robot camera](docs/views/agent1_47.png) | ![Splatt3R reconstruction of the RoboFactory scene](docs/figures/robofactory-splat.png) |

## Failure analysis

| Approach · frame 0 | Near the rail · frame 35 | Missed grasp · frame 66 |
|:---:|:---:|:---:|
| ![Arms approaching the barrier](docs/figures/approach.png) | ![Grippers reaching toward the rail](docs/figures/near-rail.png) | ![Empty grippers rising above the barrier](docs/figures/missed-grasp.png) |

Both arms rose, but the barrier stayed on the table. DP3 commanded the grippers **4–5 cm above the barrier**, compared with **0.4–1.3 cm** in the expert demonstrations.

[Replay the missed grasp](docs/views/seed_100000_failure.mp4) · [Compare the successful lift](docs/lift.png)

## Train and evaluate

<details>
<summary>Setup and commands</summary>

Install the dependencies and [download the demonstrations](Dataset/README.md). Evaluation also requires RoboFactory with the Lift Barrier environment.

```bash
python -m pip install -r requirements.txt
python Policy/train.py --mode global --data "Dataset/data/**/*.h5" --checkpoint policy.pt
python Test/evaluate.py --checkpoint policy.pt --episodes 100
```

Use `--mode local` for the baseline or `--mode xyz` for depth points. The training-only `gaussian` mode requires Splatt3R in a local `splatt3r/` checkout. [Policy checks](Test/test_policy.ipynb) cover data alignment, denoising and checkpoint reload.

</details>

## Team

Akanksh Saxena (simulation, diffusion policy, baselines, evaluation) · Thomas Figura (3D scene generation, per-agent view allocation)

University of Illinois Urbana-Champaign · ECE 494 / CS 444
