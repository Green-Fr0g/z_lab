# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP discriminator and reward calculation over strided windows."""

from __future__ import annotations

import torch
from torch import autograd, nn


class Discriminator(nn.Module):
    """Least-squares discriminator over fixed-length AMP feature windows."""

    def __init__(
        self,
        observation_dim: int,
        num_frames: int = 2,
        hidden_dims: list[int] | tuple[int, ...] = (1024, 512, 256),
    ) -> None:
        """Create the discriminator MLP for the configured AMP feature window."""
        super().__init__()
        if num_frames < 2:
            raise ValueError("AMP requires at least two frames per window")
        if observation_dim < 1 or not hidden_dims:
            raise ValueError("The AMP discriminator requires a positive feature width and at least one hidden layer")
        self.num_frames = num_frames
        self.observation_dim = observation_dim
        layers: list[nn.Module] = []
        input_dim = observation_dim * num_frames
        for output_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, output_dim), nn.ReLU()))
            input_dim = output_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(input_dim, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Return one logit per window with shape (..., 1)."""
        if windows.shape[-2:] != (self.num_frames, self.observation_dim):
            raise ValueError(
                f"Expected AMP windows with trailing shape ({self.num_frames}, {self.observation_dim}), "
                f"got {tuple(windows.shape)}"
            )
        return self.head(self.trunk(windows.flatten(-2)))

    def reward(self, windows: torch.Tensor, coefficient: float) -> torch.Tensor:
        """Compute the positive-label least-squares AMP reward for each window."""
        with torch.no_grad():
            logits = self(windows)
            return coefficient * torch.clamp(1.0 - 0.25 * (logits - 1.0).square(), min=0.0).squeeze(-1)

    def gradient_penalty(self, expert_windows: torch.Tensor, coefficient: float = 10.0) -> torch.Tensor:
        """Penalize discriminator gradient magnitude on normalized expert windows."""
        inputs = expert_windows.detach().requires_grad_(True)
        logits = self(inputs)
        gradients = autograd.grad(
            outputs=logits,
            inputs=inputs,
            grad_outputs=torch.ones_like(logits),
            create_graph=True,
            retain_graph=True,
        )[0]
        return coefficient * gradients.flatten(-2).square().sum(dim=-1).mean()
