"""SSR depth, privileged state and future-contact supervision."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_apply_yaw

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg


class DepthImage(ManagerTermBase):
    """Crop camera Z-depth and perturb only pixels occluded by robot meshes."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        camera = env.scene[cfg.params["sensor_cfg"].name]
        top, bottom, left, right = cfg.params["crop"]
        height, width = camera.image_shape
        if min(top, bottom, left, right) < 0 or (height - top - bottom, width - left - right) != (36, 36):
            raise ValueError("SSR depth crop (top, bottom, left, right) must leave a 36 x 36 image.")
        self._rows = slice(top, height - bottom)
        self._cols = slice(left, width - right)
        near, far = cfg.params["depth_range"]
        if not 0 < near < far <= camera.cfg.max_distance or cfg.params["noise_std"] < 0:
            raise ValueError("SSR requires a positive depth interval within camera range and non-negative noise.")
        self._noisy = env.cfg.observations.depth.enable_corruption and cfg.params["noise_std"] > 0
        if self._noisy and not camera.cfg.update_mesh_ids:
            raise ValueError("SSR self-occlusion noise requires update_mesh_ids=True and the terrain mesh first.")
        self._frame = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self._noise = torch.zeros((env.num_envs, 36, 36), device=env.device)

    def reset(self, env_ids=None) -> None:
        self._frame[slice(None) if env_ids is None else env_ids] = -1

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        crop: tuple[int, int, int, int],
        depth_range: tuple[float, float],
        noise_std: float,
    ) -> torch.Tensor:
        camera = env.scene[sensor_cfg.name]
        data = camera.data
        depth = data.output["distance_to_image_plane"].torch[:, self._rows, self._cols, 0]
        near, far = depth_range
        if self._noisy:
            # Multiple observation reads of one camera frame must see the same perturbation.
            changed = camera.frame != self._frame
            self._noise = torch.where(changed[:, None, None], torch.randn_like(depth) * noise_std, self._noise)
            self._frame.copy_(camera.frame)
            mesh = data.image_mesh_ids.torch[:, self._rows, self._cols, 0]
            occluded = (mesh > 0) & (depth > 0) & (depth < camera.cfg.max_distance)
            depth = torch.where(occluded, depth + self._noise, depth)
        return depth.nan_to_num(nan=far, posinf=far, neginf=near).clamp_(near, far).unsqueeze(1)


def terrain_column(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the assigned column index into terrain.column_names for AMP routing."""
    return env.scene.terrain.terrain_types.unsqueeze(-1)


def base_pose_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return root-link XYZ and XYZW quaternion for future contact labels."""
    return env.scene["robot"].data.root_link_pose_w.torch


def base_lin_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return root-link velocity in the base frame."""
    return env.scene["robot"].data.root_link_lin_vel_b.torch


class BodyPoint(ManagerTermBase):
    """Observe a link-local point such as a hand or sole center, in right-left order."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._offset = torch.tensor(cfg.params["offset"], device=env.device, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        offset: tuple[float, float, float],
        velocity: bool = False,
        world: bool = False,
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        ids = asset_cfg.body_ids
        arm = quat_apply(data.body_link_quat_w.torch[:, ids], self._offset)
        if velocity:
            omega = data.body_link_ang_vel_w.torch[:, ids]
            value = data.body_link_lin_vel_w.torch[:, ids] + torch.cross(omega, arm, dim=-1)
        else:
            value = data.body_link_pos_w.torch[:, ids] + arm
            if not world:
                value = value - data.root_link_pos_w.torch[:, None]
        if not world:
            value = quat_apply_inverse(data.root_link_quat_w.torch[:, None], value)
        return value.flatten(1)


class HeightMap(ManagerTermBase):
    """Sample yaw-aligned terrain grids around the base or each sole from the shared raster."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        rows, cols = cfg.params["shape"]
        x = torch.arange(rows, device=env.device) - (rows - 1) / 2
        y = torch.arange(cols, device=env.device) - (cols - 1) / 2
        x, y = torch.meshgrid(x, y, indexing="ij")
        self._grid = torch.stack((x, y, torch.zeros_like(x)), dim=-1).reshape(-1, 3) * cfg.params["spacing"]
        self._offset = torch.tensor(cfg.params["offset"], device=env.device, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        shape: tuple[int, int],
        spacing: float,
        offset: tuple[float, float, float],
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        if asset_cfg.body_names is None:
            pos, quat = data.root_link_pos_w.torch[:, None], data.root_link_quat_w.torch[:, None]
        else:
            pos = data.body_link_pos_w.torch[:, asset_cfg.body_ids]
            quat = data.body_link_quat_w.torch[:, asset_cfg.body_ids]
        center = pos + quat_apply(quat, self._offset)
        points = center[:, :, None] + quat_apply_yaw(quat[:, :, None], self._grid)
        height, valid, _ = env.scene.terrain.height_map.query(points[..., :2])
        return (center[..., 2:3] - height).masked_fill(~valid, 0.0).flatten(1)
