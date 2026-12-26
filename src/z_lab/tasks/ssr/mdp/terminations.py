"""Episode boundaries for the assigned SSR terrain tile."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import time_out
from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg, TerminationTermCfg


def episode_timeout(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Only bootstrap a timeout if no failure fired on this step."""
    return time_out(env) & ~env.termination_manager.terminated


def terrain_complete(env: ManagerBasedRLEnv, command_name: str, finish_margin: float) -> torch.Tensor:
    """Finish at the commanded end of a tile. Standing and omni commands have zero world speed."""
    speed = env.command_manager.get_term(command_name).forward_velocity_w
    terrain = env.scene.terrain
    cfg = terrain.cfg.terrain_generator
    length = cfg.size[0]
    left = (terrain.terrain_levels - cfg.num_rows / 2) * length
    x = env.scene["robot"].data.root_pos_w.torch[:, 0] - left
    reached = ((speed > 0) & (x >= length - finish_margin)) | ((speed < 0) & (x <= finish_margin))
    return reached & ~env.termination_manager.terminated


def outside_tile(env: ManagerBasedRLEnv, command_name: str, omni: bool) -> torch.Tensor:
    """Stop before entering an adjacent terrain row or column."""
    terrain = env.scene.terrain
    cfg = terrain.cfg.terrain_generator
    length, width = cfg.size
    pos = env.scene["robot"].data.root_pos_w.torch
    left = (terrain.terrain_levels - cfg.num_rows / 2) * length
    x = pos[:, 0] - left
    y = pos[:, 1] - terrain.env_origins[:, 1]
    outside = (x <= 0) | (x >= length) | (y.abs() >= width / 2)
    is_omni = env.command_manager.get_term(command_name).is_omnidirectional
    if omni:
        return outside & is_omni & ~env.termination_manager.terminated
    return outside & ~is_omni


class FootInGap(ManagerTermBase):
    """Check ankle height only in columns assigned to gap terrain."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        names = env.scene.terrain.column_names
        if not names:
            raise ValueError("FootInGap requires a column-based terrain curriculum.")
        self._gap_columns = torch.tensor([name == "gap" for name in names], device=env.device)

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, depth: float) -> torch.Tensor:
        terrain = env.scene.terrain
        foot_z = env.scene[asset_cfg.name].data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2]
        return self._gap_columns[terrain.terrain_types] & (foot_z.amin(dim=1) < terrain.env_origins[:, 2] - depth)
