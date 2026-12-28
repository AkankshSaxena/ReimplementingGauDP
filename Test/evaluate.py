import argparse
import csv
import platform
import sys
from pathlib import Path
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Policy.inference import PolicyInference, agents
from Policy.config import action_dim, diffusion_steps


def scalar(value):
    return bool(torch.as_tensor(value).item())


def run_episode(env, policy, seed, max_steps, visualize, video):
    np.random.seed(seed)
    torch.manual_seed(seed)
    obs, info = env.reset(seed=seed)
    steps = 0
    success = scalar(info.get("success", False))
    done = success

    if not done:
        policy.reset(obs)

    if visualize:
        env.unwrapped.render_human()

    while not done:
        for action in policy.predict():
            obs, _, terminated, truncated, info = env.step(policy.split_action(action))
            steps += 1
            success = scalar(info["success"])
            done = success or scalar(terminated) or scalar(truncated) or steps >= max_steps

            if visualize:
                env.unwrapped.render_human()

            if done:
                break
            policy.observe(obs)

    if video and steps:
        env.flush_video(name=f"seed_{seed}_{'success' if success else 'failure'}")
    elif video:
        env.flush_video(save=False, ignore_empty_transition=False)
    return success, steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace_crop", nargs=6, type=float, help="XYZ minimum followed by XYZ maximum")
    parser.add_argument("--checkpoint", default="policy.pt")
    parser.add_argument("--config", default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--max_steps", type=int, default=120)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", default="evaluation")
    parser.add_argument("--method", choices=["ddpm", "ddim"], default="ddpm")
    parser.add_argument("--steps", type=int, default=20, help="DDIM denoising steps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.episodes < 1 or args.max_steps < 1 or not 1 <= args.steps <= diffusion_steps:
        parser.error("Invalid episode, step or denoising count")
    if args.visualize and args.headless:
        parser.error("Choose either visualization or headless mode")

    import gymnasium as gym
    import robofactory

    config = args.config or str(Path(robofactory.CONFIG_DIR) / "table/lift_barrier.yaml")
    policy = PolicyInference(args.checkpoint, args.device, args.method, args.steps, args.workspace_crop)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    env = gym.make(
        "LiftBarrier-rf",
        config=config,
        obs_mode=policy.obs_mode,
        control_mode="pd_joint_pos",
        reward_mode="dense",
        render_mode="rgb_array" if args.record else None,
        sim_backend="cpu",
        render_backend="cpu" if platform.system() == "Darwin" else "gpu",
        num_envs=1
    )

    try:
        space = env.unwrapped.single_action_space
        for agent in agents:
            if space[agent].shape != (action_dim // len(agents),):
                raise ValueError(f"Unexpected action space for {agent}: {space[agent]}")

        if args.record:
            from robofactory.utils.wrappers.record import RecordEpisodeMA
            env = RecordEpisodeMA(
                env, output_dir=str(output / "videos"),
                save_trajectory=False, save_video=True,
                save_on_reset=False, video_fps=30
            )

        successes = []
        lengths = []
        with (output / "results.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["episode", "seed", "success", "steps"])
            for i in range(args.episodes):
                seed = args.seed + i
                success, steps = run_episode(env, policy, seed, args.max_steps, args.visualize, args.record)
                successes.append(success)
                lengths.append(steps)
                writer.writerow([i + 1, seed, int(success), steps])
                file.flush()
                print(f"Episode {i + 1}/{args.episodes} | Seed {seed} | Success {int(success)} | Steps {steps} | Rate {np.mean(successes):.2%}", flush=True)

        print(f"Success rate: {sum(successes)}/{len(successes)} ({np.mean(successes):.2%})")
        print(f"Average episode length: {np.mean(lengths):.1f}")
    finally:
        env.close()
