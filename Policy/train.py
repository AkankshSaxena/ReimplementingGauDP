import argparse
import glob
import math
import sys
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Policy.config import LOCAL_CAMERAS, GLOBAL_CAMERA, image_size, batch_size, epochs, lr, seed, val_ratio
from Policy.dataset import RobotDataset
from Policy.policy import DiffusionPolicy

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch_size", type=int, default=batch_size)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--max_episodes", type=int, default=0)
    parser.add_argument("--checkpoint", default="policy.pt")
    parser.add_argument("--enable_ply", action="store_true")
    parser.add_argument("--mode", choices=["local", "global", "xyz", "gaussian"], default="local")
    parser.add_argument("--workspace_crop", nargs=6, type=float, help="XYZ minimum followed by XYZ maximum")
    args = parser.parse_args()

    if args.enable_ply:
        args.mode = "gaussian"
    if args.workspace_crop and args.mode != "xyz":
        parser.error("Workspace cropping requires --mode xyz")
    cameras = (*LOCAL_CAMERAS, GLOBAL_CAMERA) if args.mode == "global" else LOCAL_CAMERAS
    size = image_size if args.mode == "global" else None
    config = dict(cameras=cameras, image_size=size, workspace_crop=args.workspace_crop)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    paths = sorted({path for pattern in args.data for path in glob.glob(pattern, recursive=True)})

    episodes = []
    for path in paths:
        with h5py.File(path, "r") as f:
            episodes.extend((path, name) for name in f if f[name]["success"][-1])
    np.random.default_rng(seed).shuffle(episodes)
    if len(episodes) < 2:
        parser.error("At least two successful demonstrations are required")
    n_val = max(1, int(len(episodes) * val_ratio))
    train_eps, val_eps = episodes[n_val:], episodes[:n_val]

    if args.max_episodes:
        train_eps = train_eps[:args.max_episodes]
        val_eps = val_eps[:max(1, args.max_episodes // 10)]
    options = dict(enable_ply=args.mode == "gaussian", cameras=cameras,
                   xyz=args.mode == "xyz", crop=args.workspace_crop)
    train_dataset = RobotDataset(train_eps, **options)
    val_dataset = RobotDataset(val_eps, **options)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = DiffusionPolicy(args.mode in ("local", "global"), len(cameras), size,
                            6 if args.mode == "gaussian" else 3)
    actions, states = train_dataset.get_statistics()
    model.action_normalizer.fit(actions)
    model.state_normalizer.fit(states)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batches = min(len(train_loader), args.max_batches) if args.max_batches else len(train_loader)
    total_steps = args.epochs * batches
    warmup = min(500, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * ((step - warmup) / max(1, total_steps - warmup)))))

    print("Device:", device)
    print("Train episodes:", len(train_eps))
    print("Val episodes:", len(val_eps))
    print("Train windows:", len(train_dataset))
    print("Val windows:", len(val_dataset))
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        train_losses = []

        for i, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            loss = model.compute_loss(batch)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_losses.append(loss.item())

            if i % 50 == 0:
                print(f"Epoch {epoch + 1} | Batch {i} | Loss {loss.item():.5f}")

            if args.max_batches and i + 1 >= args.max_batches:
                break

        model.eval()
        val_losses = []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                batch = {key: value.to(device) for key, value in batch.items()}
                loss = model.compute_loss(batch)
                val_losses.append(loss.item())

                if args.max_batches and i + 1 >= args.max_batches:
                    break

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        print(f"Epoch {epoch + 1} | Train {train_loss:.5f} | Val {val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"observation_config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "val_loss": val_loss}, args.checkpoint)
            print("Checkpoint saved")
