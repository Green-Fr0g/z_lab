from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def imu_lin_vel_b(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Root-link linear velocity at an IMU site offset, expressed in the root-link frame.

    Mirrors a MuJoCo velocimeter mounted at a fixed site (e.g. ``imu_in_pelvis``):
    ``v_site = v_link + omega x (R_link @ offset)``.
    """
    asset = env.scene[asset_cfg.name]
    data = asset.data
    quat_w = data.root_link_quat_w.torch
    lin_vel_w = data.root_link_lin_vel_w.torch
    ang_vel_w = data.root_link_ang_vel_w.torch
    offset_b = torch.tensor(offset, dtype=lin_vel_w.dtype, device=lin_vel_w.device)
    offset_w = quat_apply(quat_w, offset_b.expand_as(lin_vel_w))
    site_lin_vel_w = lin_vel_w + torch.cross(ang_vel_w, offset_w, dim=-1)
    return quat_apply_inverse(quat_w, site_lin_vel_w)


def imu_ang_vel_b(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Root-link angular velocity in the root-link frame, matching an IMU gyroscope."""
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def foot_height(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    offset: tuple[float, float, float],
) -> torch.Tensor:
    """Return sole site heights relative to the flat ground."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    rotation = matrix_from_quat(data.body_link_quat_w.torch[:, ids])
    vertical = rotation[..., 2, 0] * offset[0] + rotation[..., 2, 1] * offset[1] + rotation[..., 2, 2] * offset[2]
    return data.body_link_pos_w.torch[:, ids, 2] + vertical - env.scene.env_origins[:, 2:3]


class FootAirTime(ManagerTermBase):
    """Track time since ground contact, ignoring contacts with other robot links."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.air_time = torch.zeros((env.num_envs, 2), device=env.device)
        self.last_step = env.common_step_counter

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        index_fill_(self.air_time, env_ids, 0.0)

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        # Final and post-reset observations can be requested in the same control step.
        if self.last_step == env.common_step_counter:
            return self.air_time
        self.last_step = env.common_step_counter

        data = env.scene[sensor_cfg.name].data
        ids = sensor_cfg.body_ids
        total = data.net_forces_w_history.torch[:, : env.cfg.decimation, ids]
        internal = data.force_matrix_w_history.torch[:, : env.cfg.decimation, ids].sum(dim=3)
        airborne = (total - internal).norm(dim=-1) <= 1e-5

        # History is newest first. Count only the consecutive airborne samples.
        samples = airborne.float().cumprod(dim=1).sum(dim=1)
        self.air_time = self.air_time * airborne.all(dim=1) + samples * env.physics_dt
        self.air_time.masked_fill_(env.episode_length_buf[:, None] == 0, 0.0)
        return self.air_time


def foot_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Report ground contact for each foot, excluding self-collisions."""
    data = env.scene[sensor_cfg.name].data
    ids = sensor_cfg.body_ids
    total = data.net_forces_w.torch[:, ids]
    internal = data.force_matrix_w.torch[:, ids].sum(dim=2)
    return ((total - internal).norm(dim=-1) > 1e-5).float()


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Apply Z-MJ's signed log compression to each foot's XYZ ground force."""
    data = env.scene[sensor_cfg.name].data
    ids = sensor_cfg.body_ids
    total = data.net_forces_w.torch[:, ids]
    internal = data.force_matrix_w.torch[:, ids].sum(dim=2)
    forces = (total - internal).flatten(start_dim=1)
    return forces.sign() * torch.log1p(forces.abs())
