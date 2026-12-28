"""Train SSR using the registered RSL-RL agent configuration."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from ssr.runners import SSROnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import dump_train_configs, write_run_manifest
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import z_lab.tasks  # noqa: F401


def main() -> None:
    """Resolve task settings, launch the environment, and run PPO updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="ZLab-SSR-Unitree-G1-23DOF")
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--num-envs", "--num_envs", type=int)
    parser.add_argument("--max-iterations", "--max_iterations", type=int, help="Number of updates to run.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint", "--resume", type=Path, help="Checkpoint from a completed SSR update.")
    parser.add_argument("--run-dir", type=Path, default=Path("logs/ssr"))
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, overrides=overrides)

    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations
    if args.seed is not None:
        agent_cfg.seed = args.seed
    if min(env_cfg.scene.num_envs, agent_cfg.max_iterations) < 1:
        parser.error("Expected positive environment and iteration counts.")
    if getattr(args, "device_explicit", False):
        env_cfg.sim.device = args.device
        agent_cfg.device = args.device
    env_cfg.seed = agent_cfg.seed

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if agent_cfg.run_name:
        run_name += f"_{agent_cfg.run_name}"
    log_dir = (args.run_dir / agent_cfg.experiment_name / run_name).resolve()
    env_cfg.log_dir = str(log_dir)

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        try:
            vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = SSROnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
            runner.add_git_repo_to_log(__file__)
            if args.checkpoint is not None:
                runner.load(str(args.checkpoint.expanduser().resolve()))
            dump_train_configs(str(log_dir), env.unwrapped.cfg, agent_cfg)
            write_run_manifest(str(log_dir), library="rsl_rl", task=args.task, metadata={"agent": args.agent})
            print(f"SSR training starts at iteration {runner.current_learning_iteration} in {log_dir}")
            runner.learn(agent_cfg.max_iterations, init_at_random_ep_len=agent_cfg.init_at_random_ep_len)
        finally:
            env.close()


if __name__ == "__main__":
    main()
