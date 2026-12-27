"""Independent value models for the SSR reward groups."""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch import nn


class MultiCritic(nn.Module):
    """Estimate task, foothold, and style values in that order."""

    critic_names = ("critic_task", "critic_foothold", "critic_style")
    is_recurrent = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]] | None = None,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
    ) -> None:
        """Build one scalar MLPModel for each reward group.

        By default each critic reads the observation group with its own name.
        Supply obs_groups to select additional or different groups per critic.
        """
        super().__init__()
        if obs_groups is None:
            obs_groups = {name: [name] for name in self.critic_names}
        self.critics = nn.ModuleDict(
            {
                name: MLPModel(
                    obs,
                    obs_groups,
                    name,
                    output_dim=1,
                    hidden_dims=hidden_dims,
                    activation=activation,
                    obs_normalization=obs_normalization,
                )
                for name in self.critic_names
            }
        )

    def forward(self, obs: TensorDict, masks: torch.Tensor | None = None) -> torch.Tensor:
        """Return [..., 3] values in the order specified by critic_names."""
        return torch.cat([critic(obs, masks=masks) for critic in self.critics.values()], dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update each critic's observation statistics."""
        for critic in self.critics.values():
            critic.update_normalization(obs)
