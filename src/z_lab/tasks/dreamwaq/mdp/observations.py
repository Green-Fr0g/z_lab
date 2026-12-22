"""Ground-relative observations for rough terrain."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat


def terrain_scan(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...]) -> torch.Tensor:
    """Concatenate terrain hits and express them relative to the same root height."""
    ground = torch.cat([env.scene[name].data.ray_hits_w.torch[..., 2] for name in sensor_names], dim=1)
    root_z = env.scene["robot"].data.root_link_pos_w.torch[:, 2:3]
    return torch.nan_to_num(root_z - ground - 0.5, nan=0.0, posinf=1.0, neginf=-1.0)


def foot_height(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    offset: tuple[float, float, float],
    sensor_names: tuple[str, ...],
) -> torch.Tensor:
    """Return left and right sole clearances in meters [N, 2]."""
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
    return heights
