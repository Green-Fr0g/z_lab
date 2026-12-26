"""Per-episode terrain progression for SSR."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_ssr(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    min_command_distance: float,
    move_down_ratio: float,
) -> torch.Tensor:
    """Advance on clearance and demote on failure or poor tracking at timeout."""
    terrain = env.scene.terrain
    cmd = env.command_manager.get_term(command_name)
    done = env.termination_manager
    steps = env.episode_length_buf[env_ids]
    finished = (steps > 0) & done.dones[env_ids]
    active = finished & ~cmd.is_omnidirectional[env_ids] & ~cmd.is_standing_env[env_ids]

    # One world speed per episode. The terminal displacement includes the last physics step.
    speed = cmd.forward_velocity_w[env_ids]
    expected = speed.abs() * steps * env.step_dt
    progress = (cmd.robot.data.root_pos_w.torch[env_ids, 0] - cmd.start_x_w[env_ids]) * speed.sign()
    slow = (expected >= min_command_distance) & (progress < move_down_ratio * expected)
    failed = done.terminated[env_ids] | done.get_term("outside_tile")[env_ids]
    move_up = active & done.get_term("terrain_complete")[env_ids] & ~failed
    move_down = active & ~move_up & (failed | (done.get_term("time_out")[env_ids] & slow))

    # Flat and rough rows are interchangeable samples, not difficulty levels.
    rows = terrain.terrain_levels[env_ids]
    terrain.terrain_levels[env_ids] = torch.where(
        finished & cmd.is_omnidirectional[env_ids], torch.randint_like(rows, terrain.max_terrain_level), rows
    )
    terrain.update_env_origins(env_ids, move_up, move_down)
    obstacle = ~cmd.is_omnidirectional
    return (terrain.terrain_levels * obstacle).sum() / obstacle.sum().clamp_min(1)
