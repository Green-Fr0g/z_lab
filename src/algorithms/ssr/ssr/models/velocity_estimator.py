"""Base linear velocity estimation from proprioceptive history."""

from __future__ import annotations

from rsl_rl.models import MLPModel
from tensordict import TensorDict


class VelocityEstimator(MLPModel):
    """Predict three base-frame linear velocity components."""

    output_dim = 3

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
    ) -> None:
        """Initialize from observation groups the caller has flattened to (batch, features)."""
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim=self.output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
        )
