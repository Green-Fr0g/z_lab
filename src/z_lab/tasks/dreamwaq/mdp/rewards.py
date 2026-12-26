"""DreamWaQ action and foot rewards, with terrain terms adapted from Z-MJ and MJLab (Apache-2.0)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ActionSmoothnessL2(ManagerTermBase):
    """Penalize the squared second difference of consecutive policy actions."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.previous_previous_action = torch.zeros_like(env.action_manager.action)
        self.action_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        index_fill_(self.previous_previous_action, env_ids, 0.0)
        index_fill_(self.action_count, env_ids, 0)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        actions = env.action_manager
        second_difference = actions.action - 2.0 * actions.prev_action + self.previous_previous_action
        self.previous_previous_action.copy_(actions.prev_action)
        self.action_count.add_(1)
        return second_difference.square().sum(dim=1) * (self.action_count >= 3)


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Reward agreement between the stance phase and the sensor's contact state."""
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = (phase + phase.new_tensor(offset)) % 1.0
    reward = ((phases < threshold) == contact).float().sum(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        reward *= command.norm(dim=1) > 0.1
    return reward


def feet_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sensor_names: tuple[str, ...],
    min_force: float,
    max_residual: float,
    tolerance: float,
) -> torch.Tensor:
    """Align loaded soles to a local plane, rejecting missing rays and stair edges."""
    hits = torch.stack([env.scene[name].data.ray_hits_w.torch for name in sensor_names], dim=1)
    valid = torch.isfinite(hits).all(dim=(-2, -1))
    hits = torch.where(valid[..., None, None], hits, 0.0)
    # Least-squares fit z = ax + by to centered world-frame grid hits.
    x, y, z = (hits - hits.mean(dim=-2, keepdim=True)).unbind(-1)
    xx, yy, xy = x.square().sum(-1), y.square().sum(-1), (x * y).sum(-1)
    xz, yz = (x * z).sum(-1), (y * z).sum(-1)
    det = xx * yy - xy.square()
    a = (yy * xz - xy * yz) / det.clamp_min(1e-9)
    b = (xx * yz - xy * xz) / det.clamp_min(1e-9)
    residual = (z - a.unsqueeze(-1) * x - b.unsqueeze(-1) * y).abs().amax(-1)
    normal = torch.nn.functional.normalize(torch.stack((-a, -b, torch.ones_like(a)), dim=-1), dim=-1)
    quat = env.scene[asset_cfg.name].data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    sole_normal = matrix_from_quat(quat)[..., :, 2]
    alignment = (normal * sole_normal).sum(-1)
    contact = env.scene[sensor_cfg.name].data
    forces = contact.net_forces_w_history.torch[:, : env.cfg.decimation, sensor_cfg.body_ids, 2]
    internal = contact.force_matrix_w_history.torch[:, : env.cfg.decimation, sensor_cfg.body_ids, :, 2].sum(-1)
    loaded = (forces - internal).amin(dim=1) > min_force
    support = valid & (det > 1e-9) & (residual <= max_residual) & loaded
    return torch.where(support, (math.cos(tolerance) - alignment).clamp_min(0.0), 0.0).sum(-1)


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
