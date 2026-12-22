"""Locomotion foot rewards adapted to local terrain height (Z-MJ and MJLab, Apache-2.0)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    offset: tuple[float, float, float],
    sensor_names: tuple[str, ...],
    target_height: float,
    command_threshold: float,
) -> torch.Tensor:
    """Weight sole height error by horizontal site speed."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    rotation = matrix_from_quat(data.body_link_quat_w.torch[:, ids])
    arm = rotation[..., 0] * offset[0] + rotation[..., 1] * offset[1] + rotation[..., 2] * offset[2]
    sole_z = data.body_link_pos_w.torch[:, ids, 2] + arm[..., 2]

    left_sensor, right_sensor = sensor_names
    left = env.scene[left_sensor].data.ray_hits_w.torch[..., 2]
    right = env.scene[right_sensor].data.ray_hits_w.torch[..., 2]
    clearance = sole_z.unsqueeze(-1) - torch.stack((left, right), dim=1)
    # MJLab uses a 1 m measurement range below each sole.
    max_distance = 1.0
    valid = torch.isfinite(clearance) & (clearance <= max_distance)
    heights = torch.where(valid, clearance.clamp_min(0.0), max_distance).amin(dim=-1)
    heights = torch.where(valid.any(dim=-1), heights, sole_z.clamp(0.0, max_distance))

    velocity = data.body_link_lin_vel_w.torch[:, ids] + torch.linalg.cross(data.body_link_ang_vel_w.torch[:, ids], arm)
    cost = ((heights - target_height).abs() * velocity[..., :2].norm(dim=-1)).sum(-1)

    command = env.command_manager.get_command("base_velocity")
    speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
    return cost * (speed > command_threshold)


class FeetSwingHeight(ManagerTermBase):
    """Score peak swing height on the first contact of each foot."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.peak = torch.zeros((env.num_envs, 2), device=env.device)
        self.was_grounded = torch.zeros_like(self.peak, dtype=torch.bool)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        index_fill_(self.peak, env_ids, 0.0)
        index_fill_(self.was_grounded, env_ids, False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        offset: tuple[float, float, float],
        sensor_names: tuple[str, ...],
        target_height: float,
        command_threshold: float,
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.body_ids
        rotation = matrix_from_quat(data.body_link_quat_w.torch[:, ids])
        arm = rotation[..., 0] * offset[0] + rotation[..., 1] * offset[1] + rotation[..., 2] * offset[2]
        sole_z = data.body_link_pos_w.torch[:, ids, 2] + arm[..., 2]

        left_sensor, right_sensor = sensor_names
        left = env.scene[left_sensor].data.ray_hits_w.torch[..., 2]
        right = env.scene[right_sensor].data.ray_hits_w.torch[..., 2]
        clearance = sole_z.unsqueeze(-1) - torch.stack((left, right), dim=1)
        # MJLab uses a 1 m measurement range below each sole.
        max_distance = 1.0
        valid = torch.isfinite(clearance) & (clearance <= max_distance)
        heights = torch.where(valid, clearance.clamp_min(0.0), max_distance).amin(dim=-1)
        heights = torch.where(valid.any(dim=-1), heights, sole_z.clamp(0.0, max_distance))

        sensor = env.scene[sensor_cfg.name]
        sensor_ids = sensor_cfg.body_ids
        total = sensor.data.net_forces_w_history.torch[:, : env.cfg.decimation, sensor_ids]
        internal = sensor.data.force_matrix_w_history.torch[:, : env.cfg.decimation, sensor_ids].sum(dim=3)
        ground_force = (total - internal).norm(dim=-1)
        grounded = ground_force > 1e-5

        # Index zero is the newest physics sample. Include the previous control step at the boundary.
        previous = torch.cat((grounded[:, 1:], self.was_grounded.unsqueeze(1)), dim=1)
        touchdown = grounded & ~previous
        self.was_grounded = grounded[:, 0].clone()
        landing = touchdown.any(dim=1)
        cost = ((self.peak / target_height - 1).square() * landing).sum(-1)
        self.peak.masked_fill_(landing, 0.0)
        self.peak = torch.where(self.was_grounded, self.peak, torch.maximum(self.peak, heights))

        command = env.command_manager.get_command("base_velocity")
        speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
        return cost * (speed > command_threshold)
