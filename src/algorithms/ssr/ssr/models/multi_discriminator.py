"""Terrain-specific AMP discriminators for SSR."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from rsl_rl.modules.amp_discriminator import Discriminator
from torch import nn


class MultiDiscriminator(nn.Module):
    """Score each motion window with its terrain family's discriminator."""

    def __init__(
        self,
        observation_dim: int,
        num_discriminators: int = 5,
        num_frames: int = 5,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    ) -> None:
        """Build independent least-squares AMP discriminators."""
        super().__init__()
        if num_discriminators < 1:
            raise ValueError("num_discriminators must be positive.")

        self.num_frames = num_frames
        self.observation_dim = observation_dim
        self.discriminators = nn.ModuleList(
            Discriminator(observation_dim, num_frames, hidden_dims) for _ in range(num_discriminators)
        )

    def forward(self, windows: torch.Tensor, discriminator_ids: torch.Tensor) -> torch.Tensor:
        """Return logits (..., 1) in the original sample order.

        Windows have shape (..., num_frames, observation_dim). The caller maps
        environment terrain columns to discriminator indices before passing IDs.
        """
        return self._score(windows, discriminator_ids).unsqueeze(-1)

    @torch.no_grad()
    def reward(self, windows: torch.Tensor, discriminator_ids: torch.Tensor, coefficient: float) -> torch.Tensor:
        """Return one least-squares AMP reward per window in the original sample order."""
        return self._score(windows, discriminator_ids, reward_coefficient=coefficient)

    def gradient_penalty(
        self, expert_windows: torch.Tensor, discriminator_ids: torch.Tensor, coefficient: float = 20.0
    ) -> torch.Tensor:
        """Return the sample-averaged gradient penalty on normalized expert windows.

        Each discriminator computes a mean for its expert windows. Weight those
        means by their window counts so that every expert sample contributes equally.
        """
        penalty_sum = expert_windows.new_zeros(())
        for discriminator, indices, windows in self._iter_groups(expert_windows, discriminator_ids):
            penalty_sum = penalty_sum + indices.numel() * discriminator.gradient_penalty(windows, coefficient)
        return penalty_sum / max(discriminator_ids.numel(), 1)

    def _score(
        self, windows: torch.Tensor, discriminator_ids: torch.Tensor, reward_coefficient: float | None = None
    ) -> torch.Tensor:
        """Compute grouped logits or rewards and scatter them back to sample order."""
        output = windows.new_zeros(discriminator_ids.numel())
        for discriminator, indices, group_windows in self._iter_groups(windows, discriminator_ids):
            if reward_coefficient is None:
                scores = discriminator(group_windows).squeeze(-1)
            else:
                scores = discriminator.reward(group_windows, reward_coefficient)
            output.index_copy_(0, indices, scores.to(dtype=output.dtype))
        return output.reshape(discriminator_ids.shape)

    def _iter_groups(
        self, windows: torch.Tensor, discriminator_ids: torch.Tensor
    ) -> Iterator[tuple[Discriminator, torch.Tensor, torch.Tensor]]:
        """Yield the discriminator, flat indices, and windows for each nonempty group."""
        if windows.shape[-2:] != (self.num_frames, self.observation_dim):
            raise ValueError(
                f"Expected motion windows with trailing shape ({self.num_frames}, {self.observation_dim})."
            )
        if discriminator_ids.shape != windows.shape[:-2] or discriminator_ids.dtype != torch.long:
            raise ValueError("discriminator_ids must be a long tensor matching the window batch shape.")
        if discriminator_ids.device != windows.device:
            raise ValueError("discriminator_ids and windows must be on the same device.")
        if ((discriminator_ids < 0) | (discriminator_ids >= len(self.discriminators))).any():
            raise ValueError("discriminator_ids contains an out-of-range discriminator index.")

        flat_windows = windows.reshape(-1, self.num_frames, self.observation_dim)
        flat_ids = discriminator_ids.flatten()
        for index, discriminator in enumerate(self.discriminators):
            indices = (flat_ids == index).nonzero(as_tuple=True)[0]
            if indices.numel() > 0:
                yield discriminator, indices, flat_windows.index_select(0, indices)
