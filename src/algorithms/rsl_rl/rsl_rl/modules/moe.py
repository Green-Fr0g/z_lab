# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.mlp import MLP


class MoE(nn.Module):
    """Dense Mixture of Experts (MoE).

    The gate and all experts are MLPs that receive the same input. The gate assigns a softmax
    weight to each expert, and the weighted sum preserves the output shape of a single expert.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        hidden_dims: tuple[int, ...] | list[int],
        num_experts: int = 5,
        gate_hidden_dims: tuple[int, ...] | list[int] = (128,),
        activation: str = "elu",
    ) -> None:
        """Initialize the MoE.

        Args:
            input_dim: Dimension of the input.
            output_dim: Dimension or shape of each expert's output.
            hidden_dims: Hidden dimensions of each expert. A value of ``-1`` uses the input dimension.
            num_experts: Number of experts.
            gate_hidden_dims: Hidden dimensions of the gate. A value of ``-1`` uses the input dimension.
            activation: Activation function for the hidden layers of the gate and experts.
        """
        super().__init__()

        if num_experts < 1:
            raise ValueError("num_experts must be positive.")
        if not hidden_dims or not gate_hidden_dims:
            raise ValueError("hidden_dims and gate_hidden_dims must each specify at least one hidden layer.")
        if not isinstance(output_dim, int) and not output_dim:
            raise ValueError("output_dim must specify at least one output dimension.")

        # Create the gate and independent experts
        self.gate = MLP(input_dim, num_experts, gate_hidden_dims, activation)
        self.experts = nn.ModuleList(MLP(input_dim, output_dim, hidden_dims, activation) for _ in range(num_experts))
        self.output_ndim = 1 if isinstance(output_dim, int) else len(output_dim)

    def init_weights(self, scales: float | tuple[float, ...], gate_scales: float | tuple[float, ...] = 1.0) -> None:
        """Initialize the weights of the experts and gate.

        Args:
            scales: Orthogonal initialization gains passed to each expert's ``MLP.init_weights``.
            gate_scales: Orthogonal initialization gains passed to the gate's ``MLP.init_weights``.
        """
        self.gate.init_weights(gate_scales)
        for expert in self.experts:
            expert.init_weights(scales)

    def get_gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized expert weights of shape ``(..., num_experts)``."""
        return self.gate(x).softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MoE."""
        weights = self.get_gate_weights(x)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)

        # Broadcast each weight across all output dimensions of its expert
        for _ in range(self.output_ndim):
            weights = weights.unsqueeze(-2)
        return (expert_outputs * weights).sum(dim=-1)
