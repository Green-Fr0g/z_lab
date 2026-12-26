"""Ground-relative observations for rough terrain."""

import torch

from isaaclab.envs import ManagerBasedRLEnv


def terrain_scan(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...]) -> torch.Tensor:
    """Concatenate terrain hits and express them relative to the same root height."""
    ground = torch.cat([env.scene[name].data.ray_hits_w.torch[..., 2] for name in sensor_names], dim=1)
    root_z = env.scene["robot"].data.root_link_pos_w.torch[:, 2:3]
    return torch.nan_to_num(root_z - ground - 0.5, nan=0.0, posinf=1.0, neginf=-1.0)
