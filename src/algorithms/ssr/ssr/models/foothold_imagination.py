"""Predict future foot contacts from privileged observations and the current action."""

from __future__ import annotations

import torch
from rsl_rl.modules import MLP
from torch import nn
from torch.nn import functional as F


class FootholdImaginationModel(nn.Module):
    """Predict one isotropic Gaussian over the next contact location of each foot."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        activation: str = "elu",
        min_std: float = 1.0e-4,
    ) -> None:
        """Initialize the model with the privileged state and action widths."""
        super().__init__()
        if min(state_dim, action_dim) < 1 or min_std <= 0:
            raise ValueError("state_dim, action_dim, and min_std must be positive.")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.min_std = min_std
        self.mlp = MLP(state_dim + action_dim, (2, 3), hidden_dims, activation)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return base-frame XY means (..., 2, 2) and standard deviations (..., 2).

        The foot axis follows the task's label order. The standard deviation for
        each foot applies to both XY coordinates.
        """
        if state.shape[-1] != self.state_dim or action.shape[-1] != self.action_dim:
            raise ValueError(f"Expected state width {self.state_dim} and action width {self.action_dim}.")
        if state.shape[:-1] != action.shape[:-1]:
            raise ValueError("State and action must have matching batch dimensions.")

        prediction = self.mlp(torch.cat((state, action), dim=-1))
        return prediction[..., :2], F.softplus(prediction[..., 2]) + self.min_std
