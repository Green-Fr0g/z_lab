"""Terrain support reward for the SSR foothold predictions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import torch
from tensordict import TensorDict

from isaaclab.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class _HeightMap(Protocol):
    def query(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


class _Terrain(Protocol):
    height_map: _HeightMap
    column_names: Sequence[str]
    terrain_levels: torch.Tensor
    terrain_types: torch.Tensor


class FootholdGuidance:
    """Combine actual stance support and predicted swing support before an action."""

    def __init__(
        self,
        terrain: _Terrain,
        sole_shape: tuple[int, int],
        sole_spacing: float,
        height_tolerance: float,
        activation_level: float = 2.0,
        reward_scale: float = 0.0625,
    ) -> None:
        """Use the task's sole patch and the terrain's world-frame height map."""
        if min(*sole_shape, sole_spacing, height_tolerance, reward_scale) <= 0:
            raise ValueError("Sole grid dimensions, spacing, height tolerance and reward scale must be positive.")
        self.terrain = terrain
        self.height_tolerance = height_tolerance
        self.activation_level = activation_level
        self.reward_scale = reward_scale
        self.active = False

        device = terrain.terrain_types.device
        self.slopes = torch.tensor([name in ("slope_up", "slope_down") for name in terrain.column_names], device=device)
        self.obstacles = torch.tensor([name not in ("flat", "rough") for name in terrain.column_names], device=device)
        x = torch.arange(sole_shape[0], device=device) - (sole_shape[0] - 1) / 2
        y = torch.arange(sole_shape[1], device=device) - (sole_shape[1] - 1) / 2
        self.sole_offsets = torch.cartesian_prod(x, y) * sole_spacing
        axis = torch.arange(-1.0, 2.0, device=device)
        self.samples = torch.cartesian_prod(axis, axis)
        self.weights = torch.softmax(-0.5 * self.samples.square().sum(dim=-1), dim=0)

    def update_curriculum(self) -> None:
        """Permanently enable guidance once mean obstacle difficulty exceeds the threshold."""
        if self.active:
            return
        obstacles = self.obstacles[self.terrain.terrain_types]
        mean_level = (self.terrain.terrain_levels * obstacles).sum() / obstacles.sum().clamp_min(1)
        self.active = bool(mean_level > self.activation_level)

    @torch.no_grad()
    def reward(self, obs: TensorDict, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Return the unweighted foothold reward for each environment (SSR Eq. 2–3)."""
        device = self.sole_offsets.device
        labels = obs["foothold_label"].to(device)
        contact = labels[..., 13:15] > 0.5
        rotation = matrix_from_quat(labels[..., 3:7])
        samples = mean.to(device).unsqueeze(-2) + std.to(device)[..., None, None] * self.samples
        centers = self._world_centers(labels[..., :3], rotation, samples)

        # Predictions provide XY only, so align each imagined sole with the base heading.
        heading = torch.nn.functional.normalize(rotation[:, :2, 0], dim=-1)
        lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=-1)
        patch = self.sole_offsets @ torch.stack((heading, lateral), dim=1)
        heights, valid, gap = self.terrain.height_map.query(centers[..., None, :] + patch[:, None, None])
        surface = valid & ~gap
        peak = heights.masked_fill(~surface, -torch.inf).amax(dim=-1, keepdim=True)
        supported = surface & ((peak - heights) < self.height_tolerance)
        swing = (1.0 - supported.float().mean(dim=-1)) @ self.weights

        deficiency = torch.where(contact, obs["feet_support_deficiency"].to(device), swing)
        deficiency = deficiency.masked_fill(self.slopes[self.terrain.terrain_types, None], 0.0)
        return torch.exp(-deficiency.sum(dim=-1).square() / self.reward_scale).to(mean.device)

    def _world_centers(self, position: torch.Tensor, rotation: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """Project the base-frame samples onto terrain along the base up axis."""
        points = position[:, None, :] + samples.flatten(1, 2) @ rotation[..., :2].transpose(1, 2)
        centers = points[..., :2]
        up = rotation[:, None, :, 2]
        direction = up[..., :2] / up[..., 2:].clamp_min(0.1)
        # Refine the projection once more where the first query crosses a terrain step.
        for _ in range(2):
            height, valid, _ = self.terrain.height_map.query(centers)
            projected = points[..., :2] + (height.unsqueeze(-1) - points[..., 2:]) * direction
            centers = torch.where(valid.unsqueeze(-1), projected, centers)
        return centers.reshape_as(samples)


def build_foothold_guidance(env: ManagerBasedRLEnv) -> FootholdGuidance:
    """Bind guidance to the task terrain and reuse the stance observation's sole patch."""
    params = env.cfg.observations.feet_support_deficiency.feet_support_deficiency.params
    return FootholdGuidance(env.scene.terrain, params["shape"], params["spacing"], params["height_tolerance"])
