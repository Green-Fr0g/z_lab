"""Recurrent policy assembly for SSR."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import nn

from .encoder_decoder import SSREncoder
from .moe_actor import MoEActor
from .velocity_estimator import VelocityEstimator


class SSRPolicy(nn.Module):
    """Build actor observations from proprioception, estimated velocity, and depth."""

    is_recurrent = True

    def __init__(self, obs: TensorDict, output_dim: int, distribution_cfg: dict | None = None) -> None:
        """Initialize the policy from a one-step observation batch and the action width."""
        super().__init__()
        history = obs["policy"]
        if len(obs.batch_size) != 1 or history.ndim != 3:
            raise ValueError("Expected policy observations shaped (num_envs, frames, features).")
        frame, proprioception_dim = history.shape[-2:]
        self.encoder = SSREncoder(frame * proprioception_dim, frame=frame)

        velocity_obs = TensorDict({"history": history.flatten(-2)}, batch_size=obs.batch_size)
        self.velocity_estimator = VelocityEstimator(velocity_obs, {"velocity": ["history"]}, "velocity")

        actor_obs = TensorDict(
            {
                "proprioception": history[:, -1],
                "velocity": history.new_zeros(len(history), self.velocity_estimator.output_dim),
                "latent": history.new_zeros(len(history), self.encoder.latent_dim),
            },
            batch_size=obs.batch_size,
        )
        self.actor = MoEActor(
            actor_obs,
            {"actor": list(actor_obs.keys())},
            "actor",
            output_dim=output_dim,
            distribution_cfg=distribution_cfg,
        )

    def forward(
        self, obs: TensorDict, hidden_state: torch.Tensor | None = None, stochastic_output: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return actions and the next GRU state for a batch or a sequence."""
        actor_obs, next_hidden_state = self.get_actor_observations(obs, hidden_state)
        return self.actor(actor_obs, stochastic_output=stochastic_output), next_hidden_state

    def get_actor_observations(
        self, obs: TensorDict, hidden_state: torch.Tensor | None = None
    ) -> tuple[TensorDict, torch.Tensor]:
        """Return the actor input groups and next GRU state.

        Observations can have batch axes ``(B,)`` or ``(T, B)``. The actor
        receives the newest proprioception frame and the motion posterior mean.
        The velocity estimator uses the same history normalization as the encoder.
        """
        history = obs["policy"]
        expected_shape = (self.encoder.frame, self.encoder.proprioception_dim)
        if history.shape != (*obs.batch_size, *expected_shape):
            raise ValueError(f"Expected policy history with trailing shape {expected_shape}.")
        history_flat = history.flatten(-2)
        latent, _, next_hidden_state = self.encoder(history_flat, obs["depth"], hidden_state)
        velocity_obs = TensorDict({"history": self.encoder.normalize_history(history_flat)}, batch_size=obs.batch_size)
        actor_obs = TensorDict(
            {
                "proprioception": history[..., -1, :],
                "velocity": self.velocity_estimator(velocity_obs),
                "latent": latent,
            },
            batch_size=obs.batch_size,
        )
        return actor_obs, next_hidden_state

    def get_initial_hidden_state(self, batch_size: int) -> torch.Tensor:
        """Return a zero GRU state shaped (layers, batch_size, hidden_size)."""
        gru = self.encoder.temporal_encoder
        return gru.weight_ih_l0.new_zeros(gru.num_layers, batch_size, gru.hidden_size)

    @property
    def output_std(self) -> torch.Tensor:
        """Return the actor's current action standard deviation for the runner logger."""
        return self.actor.output_std

    def reset(self, hidden_state: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Return the next state with the completed environments cleared."""
        return hidden_state.masked_fill(dones.reshape(1, hidden_state.shape[1], 1).bool(), 0.0)

    @torch.no_grad()
    def update_normalization(self, obs: TensorDict) -> None:
        """Update encoder statistics from the latest frame of each rollout observation."""
        self.encoder.update_normalization(obs["policy"].flatten(-2))

    def as_jit(self) -> _SSRPolicyExport:
        """Return a tensor-only policy for single-step TorchScript inference."""
        return _SSRPolicyExport(self)

    def as_onnx(self, verbose: bool = False) -> _SSRPolicyExport:
        """Return a tensor-only policy for single-step ONNX inference."""
        return _SSRPolicyExport(self, verbose)


class _SSRPolicyExport(nn.Module):
    """Combine the trained encoder, velocity estimator, and actor for deployment."""

    is_recurrent = True

    def __init__(self, policy: SSRPolicy, verbose: bool = False) -> None:
        super().__init__()
        self.encoder = policy.encoder.as_jit()
        self.velocity_estimator = policy.velocity_estimator.as_jit()
        self.actor = policy.actor.as_jit()
        self.proprioception_dim = policy.encoder.proprioception_dim
        self.verbose = verbose

    def forward(
        self, history_flat: torch.Tensor, depth: torch.Tensor, h_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic joint actions and the state for the next control step."""
        latent, h_out = self.encoder(history_flat, depth, h_in)
        velocity = self.velocity_estimator(self.encoder.encoder.normalize_history(history_flat))
        inputs = torch.cat((history_flat[..., -self.proprioception_dim :], velocity, latent), dim=-1)
        return self.actor(inputs), h_out

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return representative inputs for a batch of two control steps."""
        return self.encoder.get_dummy_inputs()

    @property
    def input_names(self) -> list[str]:
        """Return the names used by the deployment interface."""
        return self.encoder.input_names

    @property
    def output_names(self) -> list[str]:
        """Return the names of joint actions and updated GRU state."""
        return ["actions", "h_out"]
