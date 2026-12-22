"""Rollout storage for DreamWaQ encoder training."""

from __future__ import annotations

import torch
from tensordict import TensorDict


class DreamWaQStorage:
    """Store policy observations and velocity targets for a rollout."""

    class Batch:
        """Encoder inputs and supervision targets for sampled transitions."""

        def __init__(
            self,
            policy_history: torch.Tensor,
            decoder_velocity: torch.Tensor,
            next_policy: torch.Tensor,
        ) -> None:
            """Keep the batch aligned by transition and environment."""
            self.policy_history = policy_history
            """Policy frames ordered newest first, shaped (batch_size, frame, policy_dim)."""

            self.decoder_velocity = decoder_velocity
            """Velocity target at the newest history frame, shaped (batch_size, velocity_dim)."""

            self.next_policy = next_policy
            """Policy observation one step later, shaped (batch_size, policy_dim)."""

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        frame: int = 5,
        strike: int = 1,
        device: str = "cpu",
    ) -> None:
        """Allocate buffers from the policy and decoder_velocity observation shapes."""
        if num_envs < 1 or num_transitions_per_env < 2:
            raise ValueError("DreamWaQ requires at least one environment and two time steps.")
        if frame < 1 or strike < 1:
            raise ValueError("Both frame and strike must be positive.")
        policy = obs["policy"]
        velocity = obs["decoder_velocity"]
        if policy.ndim != 2 or velocity.ndim != 2 or policy.shape[0] != num_envs or velocity.shape[0] != num_envs:
            raise ValueError("Expected policy and decoder_velocity observations shaped (num_envs, features).")

        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env
        self.frame = frame
        self.strike = strike
        self.device = device

        # Keep a single observation and velocity per (time, environment) pair.
        self.policy = torch.empty(num_transitions_per_env, *policy.shape, dtype=policy.dtype, device=device)
        self.decoder_velocity = torch.empty(
            num_transitions_per_env, *velocity.shape, dtype=velocity.dtype, device=device
        )
        self.dones = torch.empty(num_transitions_per_env, num_envs, dtype=torch.bool, device=device)
        self._episode_starts = torch.empty(num_transitions_per_env, num_envs, dtype=torch.long, device=device)

        self._history_offsets = torch.arange(frame, device=device) * strike
        self._valid_pairs: torch.Tensor | None = None
        self.step = 0

    @torch.no_grad()
    def add_transition(self, obs: TensorDict, dones: torch.Tensor) -> None:
        """Store observations at t and whether the action at t ended the episode."""
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("DreamWaQ buffer overflow! Call clear() before adding new transitions.")

        policy = obs["policy"]
        velocity = obs["decoder_velocity"]
        if policy.shape != self.policy.shape[1:] or velocity.shape != self.decoder_velocity.shape[1:]:
            raise ValueError("Policy and decoder velocity must match the storage shapes.")
        if dones.numel() != self.num_envs:
            raise ValueError("Expected one done flag per environment.")

        self.policy[self.step].copy_(policy)
        self.decoder_velocity[self.step].copy_(velocity)
        self.dones[self.step].copy_(dones.reshape(self.num_envs))
        starts = self._episode_starts[self.step]
        if self.step == 0:
            starts.zero_()
        else:
            starts.copy_(self._episode_starts[self.step - 1])
            starts.masked_fill_(self.dones[self.step - 1], self.step)
        self.step += 1
        self._valid_pairs = None

    @property
    def valid_pairs(self) -> torch.Tensor:
        """Cache eligible (step, environment) indices across all epochs of this rollout."""
        if self._valid_pairs is None:
            self._valid_pairs = (~self.dones[: self.step][:-1]).nonzero()
        return self._valid_pairs

    def sample(self, batch_size: int) -> Batch:
        """Sample with replacement only where t and t+1 belong to the same episode."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")

        valid = self.valid_pairs
        if valid.shape[0] == 0:
            raise ValueError("No same-episode policy pairs available for DreamWaQ sampling.")
        indices = torch.randint(valid.shape[0], (batch_size,), device=self.device)
        steps, env_ids = valid[indices].unbind(dim=1)

        # Clip only history at the first available frame of the episode.
        history_steps = steps[:, None] - self._history_offsets
        history_steps = torch.maximum(history_steps, self._episode_starts[steps, env_ids, None])
        return self.Batch(
            policy_history=self.policy[history_steps, env_ids[:, None]],
            decoder_velocity=self.decoder_velocity[steps, env_ids],
            next_policy=self.policy[steps + 1, env_ids],
        )

    def clear(self) -> None:
        """Start a new rollout with no available samples."""
        self.step = 0
        self._valid_pairs = None
