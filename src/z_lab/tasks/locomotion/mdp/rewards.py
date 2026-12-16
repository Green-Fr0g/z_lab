"""Flat velocity rewards adapted from Z-MJ and MJLab (Apache-2.0)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_linear_velocity(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Track body-frame planar commands and suppress vertical motion."""
    velocity = env.scene["robot"].data.root_link_lin_vel_b.torch
    command = env.command_manager.get_command("base_velocity")
    error = (command[:, :2] - velocity[:, :2]).square().sum(-1) + 2 * velocity[:, 2].square()
    return torch.exp(-error / std**2)


def track_angular_velocity(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Track yaw rate with zero target roll and pitch rates."""
    velocity = env.scene["robot"].data.root_link_ang_vel_b.torch
    command = env.command_manager.get_command("base_velocity")
    error = (command[:, 2] - velocity[:, 2]).square() + velocity[:, :2].square().sum(-1)
    return torch.exp(-error / std**2)


def upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, std: float) -> torch.Tensor:
    """Reward alignment of the torso with the vertical axis."""
    quat = env.scene[asset_cfg.name].data.body_link_quat_w.torch[:, asset_cfg.body_ids[0]]
    down = torch.zeros_like(quat[:, :3])
    down[:, 2] = -1
    gravity = quat_apply_inverse(quat, down)
    return torch.exp(-gravity[:, :2].square().sum(-1) / std**2)


def body_angular_velocity_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize torso angular velocity about world X and Y."""
    velocity = env.scene[asset_cfg.name].data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids[0]]
    return velocity[:, :2].square().sum(-1)


def angular_momentum_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Compute squared whole-body angular momentum about the system center of mass."""
    data = env.scene["robot"].data
    mass = data.body_mass.torch.unsqueeze(-1)
    position = data.body_com_pos_w.torch
    center = (position * mass).sum(1, keepdim=True) / mass.sum(1, keepdim=True)
    orbital = torch.linalg.cross(position - center, mass * data.body_com_lin_vel_w.torch)
    # Rotate each link's spin momentum from its local inertia frame into world coordinates.
    quat = data.body_com_quat_w.torch
    omega = quat_apply_inverse(quat, data.body_link_ang_vel_w.torch)
    inertia = data.body_inertia.torch.unflatten(-1, (3, 3))
    spin = quat_apply(quat, (inertia @ omega.unsqueeze(-1)).squeeze(-1))
    return (orbital + spin).sum(1).square().sum(-1)


class VariablePosture(ManagerTermBase):
    """Use joint-specific walking and running tolerances in policy joint order."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.std = torch.tensor(cfg.params["joint_std"], device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        joint_std: list[tuple[float, float]],
        walking_threshold: float,
        running_threshold: float,
        standing_std: float,
    ) -> torch.Tensor:
        command = env.command_manager.get_command("base_velocity")
        speed = (command[:, :2].norm(dim=-1) + command[:, 2].abs()).unsqueeze(-1)

        std = torch.where(speed >= running_threshold, self.std[:, 1], self.std[:, 0])
        std = torch.where(speed < walking_threshold, standing_std, std)
        data = env.scene[asset_cfg.name].data
        error = data.joint_pos.torch[:, asset_cfg.joint_ids] - data.default_joint_pos.torch[:, asset_cfg.joint_ids]
        return torch.exp(-(error / std).square().mean(-1))


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Reward foot contact matching the requested alternating stance phases."""
    sensor = env.scene[sensor_cfg.name]
    total = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids]
    internal = sensor.data.force_matrix_w.torch[:, sensor_cfg.body_ids].sum(dim=2)
    contact = (total - internal).norm(dim=-1) > 1e-5
    phase = (env.episode_length_buf * env.step_dt / period).unsqueeze(1)
    phases = (phase + phase.new_tensor(offset)) % 1.0
    reward = ((phases < threshold) == contact).float().sum(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        reward *= command.norm(dim=1) > 0.1
    return reward


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    offset: tuple[float, float, float],
    target_height: float,
    command_threshold: float,
) -> torch.Tensor:
    """Weight sole height error by horizontal site speed."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    rotation = matrix_from_quat(data.body_link_quat_w.torch[:, ids])
    arm = rotation[..., 0] * offset[0] + rotation[..., 1] * offset[1] + rotation[..., 2] * offset[2]
    height = data.body_link_pos_w.torch[:, ids, 2] + arm[..., 2] - env.scene.env_origins[:, 2:3]
    velocity = data.body_link_lin_vel_w.torch[:, ids] + torch.linalg.cross(data.body_link_ang_vel_w.torch[:, ids], arm)
    cost = ((height - target_height).abs() * velocity[..., :2].norm(dim=-1)).sum(-1)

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
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        offset: tuple[float, float, float],
        target_height: float,
        command_threshold: float,
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.body_ids
        rotation = matrix_from_quat(data.body_link_quat_w.torch[:, ids])
        arm = rotation[..., 0] * offset[0] + rotation[..., 1] * offset[1] + rotation[..., 2] * offset[2]
        height = data.body_link_pos_w.torch[:, ids, 2] + arm[..., 2] - env.scene.env_origins[:, 2:3]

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
        self.peak = torch.where(self.was_grounded, self.peak, torch.maximum(self.peak, height))

        command = env.command_manager.get_command("base_velocity")
        speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
        return cost * (speed > command_threshold)


def feet_slip(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    offset: tuple[float, float, float],
    command_threshold: float,
) -> torch.Tensor:
    """Penalize squared horizontal sole speed in stance."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    rotation = matrix_from_quat(data.body_link_quat_w.torch[:, ids])
    arm = rotation[..., 0] * offset[0] + rotation[..., 1] * offset[1] + rotation[..., 2] * offset[2]
    velocity = data.body_link_lin_vel_w.torch[:, ids] + torch.linalg.cross(data.body_link_ang_vel_w.torch[:, ids], arm)

    sensor = env.scene[sensor_cfg.name]
    sensor_ids = sensor_cfg.body_ids
    total = sensor.data.net_forces_w.torch[:, sensor_ids]
    internal = sensor.data.force_matrix_w.torch[:, sensor_ids].sum(dim=2)
    ground_force = (total - internal).norm(dim=-1)
    cost = (velocity[..., :2].square().sum(-1) * (ground_force > 1e-5)).sum(-1)

    command = env.command_manager.get_command("base_velocity")
    speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
    return cost * (speed > command_threshold)


class SoftLanding(ManagerTermBase):
    """Penalize foot-ground impact force at the start of each contact."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.was_grounded = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.bool)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        index_fill_(self.was_grounded, env_ids, False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        command_threshold: float,
    ) -> torch.Tensor:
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
        cost = (ground_force * touchdown).sum(dim=(1, 2))

        command = env.command_manager.get_command("base_velocity")
        speed = command[:, :2].norm(dim=-1) + command[:, 2].abs()
        return cost * (speed > command_threshold)


def self_collision_cost(env: ManagerBasedRLEnv, force_threshold: float) -> torch.Tensor:
    """Count physics steps with at least one above-threshold robot pair."""
    forces = env.scene["contact_forces"].data.force_matrix_w_history.torch
    return (forces.norm(dim=-1) > force_threshold).any(dim=(2, 3)).float().sum(-1)
