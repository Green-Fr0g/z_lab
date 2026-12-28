"""Play and export an SSR policy from a training checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.utils import resolve_class
from ssr.runners.exporter import export_policy

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import resolve_checkpoint_selector
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import z_lab.tasks  # noqa: F401


def main() -> None:
    """Load the inference models, export the policy, and play in the environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="ZLab-SSR-Unitree-G1-23DOF")
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", default="latest", help="Checkpoint path or 'latest'.")
    parser.add_argument("--run-dir", type=Path, default=Path("logs/ssr"))
    parser.add_argument("--export-dir", type=Path, help="Defaults to 'exported' next to the checkpoint.")
    parser.add_argument("--num-envs", "--num_envs", type=int)
    parser.add_argument("--num-steps", type=int, help="Limit playback steps. Use 0 to export without stepping.")
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, overrides=overrides, play_mode=True)
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if env_cfg.scene.num_envs < 1 or (args.num_steps is not None and args.num_steps < 0):
        parser.error("Expected a positive environment count and nonnegative playback step count.")
    if getattr(args, "device_explicit", False):
        env_cfg.sim.device = args.device
    env_cfg.seed = agent_cfg.seed

    if args.checkpoint == "latest":
        args.checkpoint = resolve_checkpoint_selector(
            str(args.run_dir / agent_cfg.experiment_name),
            "latest",
            library="rsl_rl",
            task=args.task,
            checkpoint_pattern=r"model_\d+\.pt",
            metadata={"agent": args.agent},
        )
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    env_cfg.log_dir = str(checkpoint_path.parent)
    export_dir = args.export_dir or checkpoint_path.parent / "exported"

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        try:
            vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            obs = vec_env.get_observations()
            policy_class, policy_cfg = resolve_class(agent_cfg.actor.to_dict())
            policy = policy_class(obs, vec_env.num_actions, **policy_cfg).to(vec_env.device)
            policy.actor.load_state_dict(checkpoint["actor_state_dict"])
            policy.encoder.load_state_dict(checkpoint["encoder_state_dict"])
            policy.velocity_estimator.load_state_dict(checkpoint["velocity_estimator_state_dict"])
            policy.eval()

            files = export_policy(policy, vec_env, export_dir)
            print("SSR deployment files: " + ", ".join(map(str, files)))
            hidden_state = policy.get_initial_hidden_state(vec_env.num_envs)
            step = 0
            with torch.inference_mode():
                while (args.num_steps is None or step < args.num_steps) and vec_env.unwrapped.sim.is_running():
                    actions, hidden_state = policy(obs, hidden_state)
                    obs, _, dones, _ = vec_env.step(actions)
                    hidden_state = policy.reset(hidden_state, dones)
                    step += 1
            print(f"SSR playback completed {step} steps.")
        finally:
            env.close()


if __name__ == "__main__":
    main()
