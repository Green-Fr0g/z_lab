"""Mixture-of-experts model for vector observations."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.modules.moe import MoE
from rsl_rl.utils import resolve_class, unpad_trajectories

from .mlp_model import MLPModel


class MoEModel(MLPModel):
    """Mix expert predictions before applying the optional output distribution."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (1024, 512, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        num_experts: int = 5,
        gate_hidden_dims: tuple[int, ...] | list[int] = (128,),
    ) -> None:
        """Initialize the MoE model.

        Args:
            obs: Sample observations used to infer input dimensions.
            obs_groups: Mapping from observation sets to observation groups.
            obs_set: Observation set used by this model.
            output_dim: Dimension of the model output.
            hidden_dims: Hidden dimensions of each expert.
            activation: Hidden activation function for the experts and gate.
            obs_normalization: Whether to normalize the selected observations.
            distribution_cfg: Optional configuration for the output distribution.
            num_experts: Number of experts.
            gate_hidden_dims: Hidden dimensions of the gate.
        """
        # Initialize the module directly because MLPModel constructs its own MLP head.
        nn.Module.__init__(self)
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)
        self.obs_normalization = obs_normalization
        self.obs_normalizer = EmpiricalNormalization(self.obs_dim) if obs_normalization else nn.Identity()

        self.distribution: Distribution | None = None
        if distribution_cfg is not None:
            dist_class, dist_cfg = resolve_class(distribution_cfg)
            self.distribution = dist_class(output_dim, **dist_cfg)

        self.mlp = MoE(
            input_dim=self._get_latent_dim(),
            output_dim=self.distribution.input_dim if self.distribution is not None else output_dim,
            hidden_dims=hidden_dims,
            num_experts=num_experts,
            gate_hidden_dims=gate_hidden_dims,
            activation=activation,
        )
        if self.distribution is not None:
            for expert in self.mlp.experts:
                self.distribution.init_mlp_weights(expert)

    def get_gate_weights(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Return the expert weights for the observations used by the model."""
        if masks is not None and not self.is_recurrent:
            obs = unpad_trajectories(obs, masks)
        return self.mlp.get_gate_weights(self.get_latent(obs, masks, hidden_state))
