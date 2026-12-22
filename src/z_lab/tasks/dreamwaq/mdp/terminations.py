"""Termination terms for uneven terrain."""

import torch

from isaaclab.envs import ManagerBasedRLEnv


def low_base(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], minimum_height: float) -> torch.Tensor:
    """Terminate on low root clearance or a missing ground hit under the root."""
    (name,) = sensor_names
    hits = env.scene[name].data.ray_hits_w.torch
    ground = hits[:, hits.shape[1] // 2, 2]
    height = env.scene["robot"].data.root_link_pos_w.torch[:, 2] - ground
    return ~torch.isfinite(ground) | (height < minimum_height)
