"""SSR dynamics, camera calibration and terrain-aware episode starts."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg, SceneEntityCfg


class RandomizeMotorStrength(ManagerTermBase):
    """Scale each implicit drive's torque limit independently from its nominal value."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params["asset_cfg"].name]
        self._limits = robot.data.joint_effort_limits.torch.clone()

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        strength_range: tuple[float, float],
    ):
        robot = env.scene[asset_cfg.name]
        rows = slice(None) if env_ids is None else env_ids
        nominal = self._limits[rows][:, asset_cfg.joint_ids]
        robot.write_joint_effort_limit_to_sim_index(
            limits=nominal * torch.empty_like(nominal).uniform_(*strength_range),
            joint_ids=asset_cfg.joint_ids,
            env_ids=env_ids,
        )


def randomize_depth_camera(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    sensor_cfg: SceneEntityCfg,
    position_range: tuple[float, float],
    rotation_range: tuple[float, float],
    fov_range: tuple[float, float],
):
    """Randomize the camera's nominal link-relative mount and both fields of view in radians."""
    camera = env.scene[sensor_cfg.name]
    rows = slice(None) if env_ids is None else env_ids
    # MultiMeshRayCasterCamera stores link-relative offsets in Warp buffers.
    positions = wp.to_torch(camera._offset_pos_wp)
    rotations = wp.to_torch(camera._offset_quat_wp)
    offset = camera.cfg.offset
    count = positions[rows].shape[0]
    positions[rows] = positions.new_tensor(offset.pos) + positions.new_empty(count, 3).uniform_(*position_range)
    nominal = math_utils.convert_camera_frame_orientation_convention(
        rotations.new_tensor([offset.rot]), origin=offset.convention, target="world"
    )
    delta = rotations.new_empty(count, 3).uniform_(*rotation_range)
    rotations[rows] = math_utils.quat_mul(nominal.expand(count, -1), math_utils.quat_from_euler_xyz(*delta.unbind(-1)))

    pattern = camera.cfg.pattern_cfg
    matrices = torch.eye(3, device=env.device).repeat(count, 1, 1)
    for axis, size, aperture, shift in (
        (0, pattern.width, pattern.horizontal_aperture, pattern.horizontal_aperture_offset),
        (1, pattern.height, pattern.vertical_aperture, pattern.vertical_aperture_offset),
    ):
        angle = 2 * math.atan(aperture / (2 * pattern.focal_length))
        angle = angle + positions.new_empty(count).uniform_(*fov_range)
        focal = size / (2 * (angle / 2).tan())
        matrices[:, axis, axis] = focal
        matrices[:, axis, 2] = size / 2 + shift * focal
    camera.set_intrinsic_matrices(matrices, focal_length=pattern.focal_length, env_ids=rows)


class ResetBase(ManagerTermBase):
    """Start at the generator origin, facing +X on obstacles and any direction on omni terrain."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        ranges = env.cfg.commands.base_velocity.terrain_ranges
        self._omni = torch.tensor(
            [ranges[name].lin_vel_x is not None for name in env.scene.terrain.column_names], device=env.device
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice,
        asset_cfg: SceneEntityCfg,
        yaw_range: tuple[float, float],
        omni_yaw_range: tuple[float, float],
    ):
        robot = env.scene[asset_cfg.name]
        pose = robot.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += env.scene.env_origins[env_ids]
        omni = self._omni[env.scene.terrain.terrain_types[env_ids]]
        yaw = torch.where(
            omni, pose.new_empty(len(pose)).uniform_(*omni_yaw_range), pose.new_empty(len(pose)).uniform_(*yaw_range)
        )
        zeros = torch.zeros_like(yaw)
        pose[:, 3:] = math_utils.quat_mul(math_utils.quat_from_euler_xyz(zeros, zeros, yaw), pose[:, 3:])
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        robot.write_root_velocity_to_sim_index(
            root_velocity=robot.data.default_root_vel.torch[env_ids], env_ids=env_ids
        )


def refresh_reset_kinematics(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice) -> None:
    """Make reset link poses available to depth raycasts before the next physics step."""
    env.sim.forward()
