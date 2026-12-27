"""Exercise a registered SSR environment with random actions, including a forced timeout."""

import argparse

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import load_cfg_from_registry

import z_lab.tasks  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="ZLab-SSR-Unitree-G1-23DOF")
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--play", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num-envs and --steps must be positive")

    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 42
    cfg.sim.physics = cfg.sim.physics.newton_mjwarp
    if args.play:
        cfg.play_mode()
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            raw = env.unwrapped
            terrain = raw.scene.terrain
            obs, _ = env.reset()
            print({key: tuple(value.shape) for key, value in obs.items()})
            robot = raw.scene["robot"]
            assert env.action_space.shape[-1] == robot.num_joints
            for step in range(args.steps):
                force_timeout = step in (0, 6)
                if force_timeout:
                    raw.episode_length_buf[0] = raw.max_episode_length - 1
                previous = obs["policy"].clone()
                action = 0.3 * torch.randn(env.action_space.shape, device=raw.device)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated | truncated
                torch.testing.assert_close(obs["policy"][~done, :-1], previous[~done, 1:])
                if force_timeout:
                    assert truncated[0]
                # Isaac Lab reuses extras. Only read terminal rows from this step.
                if done.any():
                    final = info["final_obs"]
                    torch.testing.assert_close(final["critic_task"][done, -robot.num_joints :], action[done])
                    torch.testing.assert_close(final["critic_foothold"][done], final["foothold"][done, -280:])
                    assert not obs["policy"][done, :, -robot.num_joints :].any()
                assert torch.isfinite(reward).all() and all(torch.isfinite(x).all() for x in obs.values())
                torch.testing.assert_close(obs["amp_terrain"][:, 0], terrain.terrain_types)
                torch.testing.assert_close(obs["critic_foothold"], obs["foothold"][:, -280:])
                rho = obs["feet_support_deficiency"]
                assert rho.shape == (raw.num_envs, 2) and ((rho >= 0) & (rho <= 1)).all()
            print(f"Passed {args.steps} steps in {raw.num_envs} environments.")
        finally:
            env.close()


if __name__ == "__main__":
    main()
