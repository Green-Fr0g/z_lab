"""SSR locomotion rewards (Appendix A.3, Tables 6 and 7)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from z_lab.tasks.locomotion.mdp.observations import foot_contact

from .observations import BodyPoint, base_lin_vel

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg


def track_lin_vel_xy_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Match the root-link velocity observed by SSR, including when the base COM is randomized."""
    error = base_lin_vel(env)[:, :2] - env.command_manager.get_command(command_name)[:, :2]
    return torch.exp(-error.square().sum(-1) / std**2)


def orientation_exp(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    gravity = env.scene["robot"].data.projected_gravity_b.torch
    return torch.exp(-gravity[:, :2].square().sum(-1) / std**2)


def ang_vel_xy_exp(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    omega = env.scene["robot"].data.root_link_ang_vel_b.torch
    return torch.exp(-omega[:, :2].square().sum(-1) / std**2)


def base_height_exp(env: ManagerBasedRLEnv, target_height: float, std: float) -> torch.Tensor:
    pos = env.scene["robot"].data.root_link_pos_w.torch
    ground, valid, gap = env.scene.terrain.height_map.query(pos[:, :2])
    reward = torch.exp(-(pos[:, 2] - ground - target_height).square() / std**2)
    return reward.masked_fill(~valid | gap, 0.0)


def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.action_manager.action - env.action_manager.prev_action).square().mean(-1)


class ActionSmoothness(ManagerTermBase):
    """Second difference of raw policy actions, with zero history at episode start."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._older = torch.zeros_like(env.action_manager.action)

    def reset(self, env_ids=None) -> None:
        self._older[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        actions = env.action_manager
        diff = actions.action - 2 * actions.prev_action + self._older
        self._older.copy_(actions.prev_action)
        return diff.square().mean(-1)


def joint_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.joint_vel.torch[:, ids] / data.joint_vel_limits.torch[:, ids]).square().mean(-1)


def joint_torque_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.computed_torque.torch[:, ids] / data.joint_effort_limits.torch[:, ids]).square().mean(-1)


def joint_deviation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.joint_pos.torch[:, ids] - data.default_joint_pos.torch[:, ids]).abs().mean(-1)


def joint_pos_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    pos = data.joint_pos.torch[:, asset_cfg.joint_ids]
    low, high = data.joint_pos_limits.torch[:, asset_cfg.joint_ids].unbind(-1)
    return ((pos < low) | (pos > high)).float().mean(-1)


def joint_vel_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.joint_vel.torch[:, ids].abs() > data.joint_vel_limits.torch[:, ids]).float().mean(-1)


def joint_torque_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    return (data.computed_torque.torch[:, ids].abs() > data.joint_effort_limits.torch[:, ids]).float().mean(-1)


def stand_still(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, command_threshold: float
) -> torch.Tensor:
    standing = env.command_manager.get_command(command_name).norm(dim=-1) <= command_threshold
    return joint_deviation_l1(env, asset_cfg) * standing


class SingleSupport(ManagerTermBase):
    """Remember the most recent single-support step independently for each environment."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._window = math.floor(cfg.params["support_window"] / env.step_dt + 1e-6)
        self._age = torch.full((env.num_envs,), self._window + 1, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None) -> None:
        self._age[slice(None) if env_ids is None else env_ids] = self._window + 1

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        command_threshold: float,
        support_window: float,
    ) -> torch.Tensor:
        single = foot_contact(env, sensor_cfg).sum(-1) == 1
        self._age.add_(1).masked_fill_(single, 0)
        standing = env.command_manager.get_command(command_name).norm(dim=-1) <= command_threshold
        return (standing | (self._age <= self._window)).float()


class FeetContactVelocity(BodyPoint):
    """Squared vertical impact or horizontal slip velocity at the observed sole points."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        offset: tuple[float, float, float],
        vertical: bool,
    ) -> torch.Tensor:
        velocity = super().__call__(env, asset_cfg, offset, velocity=True, world=True).view(env.num_envs, 2, 3)
        speed_sq = velocity[..., 2].square() if vertical else velocity[..., :2].square().sum(-1)
        return (speed_sq * foot_contact(env, sensor_cfg)).sum(-1)


def feet_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, target_air_time: float) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    first = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    excess = (sensor.data.last_air_time.torch[:, sensor_cfg.body_ids] - target_air_time).clamp_min(0)
    return (excess * first * foot_contact(env, sensor_cfg)).sum(-1)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, stumble_ratio: float) -> torch.Tensor:
    data = env.scene[sensor_cfg.name].data
    ids = sensor_cfg.body_ids
    forces = data.net_forces_w.torch[:, ids] - data.force_matrix_w.torch[:, ids].sum(2)
    return (forces[..., :2].norm(dim=-1) > stumble_ratio * forces[..., 2].abs()).float().sum(-1)


class FeetLateralDistance(BodyPoint):
    """Saturate at the minimum lateral sole separation in the base frame."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        offset: tuple[float, float, float],
        min_distance: float,
        std: float,
    ) -> torch.Tensor:
        pos = super().__call__(env, asset_cfg, offset).view(env.num_envs, 2, 3)
        distance = (pos[:, 0, 1] - pos[:, 1, 1]).abs()
        return torch.exp((distance - min_distance).clamp_max(0) / std**2)
