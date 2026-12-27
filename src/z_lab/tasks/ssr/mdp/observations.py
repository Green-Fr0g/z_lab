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


class _HeightMapCache:
    """One grid shared by observation terms in the same environment."""

    def __init__(self):
        self.step = -1
        self.samples = None
        self.reset_ids = None


class HeightMap(ManagerTermBase):
    """Sample yaw-aligned terrain grids around the base or each sole from the shared raster."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # SceneEntityCfg still has host IDs here, before the manager moves them to the device.
        asset = cfg.params["asset_cfg"]
        ids = asset.body_ids
        bodies = None if asset.body_names is None else (ids if isinstance(ids, slice) else tuple(ids))
        key = (asset.name, bodies, tuple(cfg.params["shape"]), cfg.params["spacing"], tuple(cfg.params["offset"]))
        if not hasattr(env, "_ssr_height_maps"):
            env._ssr_height_maps = {}
        self._cache = env._ssr_height_maps.setdefault(key, _HeightMapCache())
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
        relative, valid, _ = self._sample(env, asset_cfg)
        return relative.masked_fill(~valid, 0.0).flatten(1)

    def _sample(
        self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache = self._cache
        step = env.common_step_counter
        if cache.samples is None or cache.step != step:
            cache.samples = self._query(env, asset_cfg, slice(None))
            cache.step = step
        elif cache.reset_ids is not None:
            # Same-step autoreset: the terminal frame already sampled all environments.
            ids = cache.reset_ids
            for previous, current in zip(cache.samples, self._query(env, asset_cfg, ids), strict=True):
                previous[ids] = current
        cache.reset_ids = None
        return cache.samples

    def reset(self, env_ids=None) -> None:
        cache = self._cache
        if env_ids is None or isinstance(env_ids, slice):
            cache.samples = None
        elif cache.reset_ids is not None and cache.reset_ids is not env_ids:
            # Multiple independent resets before the next read require a full refresh.
            cache.samples = None
        cache.reset_ids = env_ids

    def _query(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, rows) -> tuple[torch.Tensor, ...]:
        data = env.scene[asset_cfg.name].data
        if asset_cfg.body_names is None:
            pos, quat = data.root_link_pos_w.torch[rows, None], data.root_link_quat_w.torch[rows, None]
        else:
            pos = data.body_link_pos_w.torch[rows][:, asset_cfg.body_ids]
            quat = data.body_link_quat_w.torch[rows][:, asset_cfg.body_ids]
        center = pos + quat_apply(quat, self._offset)
        points = center[:, :, None] + quat_apply_yaw(quat[:, :, None], self._grid)
        height, valid, gap = env.scene.terrain.height_map.query(points[..., :2])
        return center[..., 2:3] - height, valid, gap


class FeetSupportDeficiency(HeightMap):
    """Unsupported fraction per sole (Eq. 2). Contact and slope gating belong to the reward."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        shape: tuple[int, int],
        spacing: float,
        offset: tuple[float, float, float],
        height_tolerance: float,
    ) -> torch.Tensor:
        relative, valid, gap = self._sample(env, asset_cfg)
        supported = valid & ~gap & (relative < height_tolerance)
        return (~supported).float().mean(dim=-1)
