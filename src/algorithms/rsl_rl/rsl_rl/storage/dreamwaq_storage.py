"""Replay storage for DreamWaQ encoder training."""

from __future__ import annotations

import torch
from collections.abc import Generator
from tensordict import TensorDict


class DreamWaQStorage:
    """Keep raw time-major frames and assemble same-episode windows on demand."""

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
        observation_dim: int,
        capacity: int,
        device: str | torch.device = "cpu",
        frame: int = 5,
        strike: int = 1,
    ) -> None:
        """Allocate one ring slot per control step across all environments."""
        if min(num_envs, observation_dim, frame, strike) < 1:
            raise ValueError("Environment count, observation dimension, frame and strike must be positive.")
        if capacity < (frame - 1) * strike + 2:
            raise ValueError("Capacity must fit a full history and one real successor.")
        self.capacity = capacity
        self.device = torch.device(device)
        self.policy = torch.empty(capacity, num_envs, observation_dim, device=self.device)
        self.decoder_velocity = torch.empty(capacity, num_envs, 3, device=self.device)
        self.dones = torch.empty(capacity, num_envs, dtype=torch.bool, device=self.device)
        self.step = 0
        self.size = 0
        self._offsets = torch.arange(frame, device=self.device) * strike
        self._indices = torch.empty(0, 3, dtype=torch.long, device=self.device)

    @property
    def num_samples(self) -> int:
        """Number of valid (time, environment) pairs available for replay."""
        return len(self._indices)

    @torch.no_grad()
    def insert(self, observations: TensorDict, dones: torch.Tensor) -> None:
        """Append raw PPO frames and index eligible targets once per rollout."""
        policy = observations["policy"]
        velocity = observations["decoder_velocity"]
        length = len(observations)
        if not length or policy.shape != (length, *self.policy.shape[1:]):
            raise ValueError("Expected policy observations shaped (steps, environments, observation_dim).")
        if velocity.shape != (length, *self.decoder_velocity.shape[1:]) or dones.shape != (*velocity.shape[:2], 1):
            raise ValueError("Expected a velocity vector and a done flag per step and environment.")

        dones = dones.squeeze(-1)
        end = (self.step + length) % self.capacity
        count = min(length, self.capacity)
        slots = (end - count + torch.arange(count, device=self.device)) % self.capacity
        self.policy[slots] = policy[-count:]
        self.decoder_velocity[slots] = velocity[-count:]
        self.dones[slots] = dones[-count:].bool()
        self.step = end
        self.size = min(self.size + length, self.capacity)

        # Exclude the newest frame until its real successor arrives.
        times = torch.arange(self.size, device=self.device)
        slots = (self.step - self.size + times) % self.capacity
        done = self.dones[slots[:-1]]
        # Pad from the oldest retained frame or the most recent reset, whichever came later.
        starts = torch.zeros_like(done, dtype=torch.long)
        starts[1:] = (times[1:-1, None] * done[:-1]).cummax(dim=0).values
        steps, envs = (~done).nonzero(as_tuple=True)
        ages = steps - starts[steps, envs]
        self._indices = torch.stack((slots[steps], envs, ages), dim=1)

    def sample(self, batch_size: int) -> Batch:
        """Draw valid targets uniformly with replacement and gather newest-first histories."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if not self.num_samples:
            raise RuntimeError("Cannot sample from an empty DreamWaQ replay buffer.")
        indices = torch.randint(self.num_samples, (batch_size,), device=self.device)
        steps, envs, ages = self._indices[indices].unbind(dim=1)
        offsets = torch.minimum(self._offsets, ages[:, None])
        history = (steps[:, None] - offsets) % self.capacity
        return self.Batch(
            policy_history=self.policy[history, envs[:, None]],
            decoder_velocity=self.decoder_velocity[steps, envs],
            next_policy=self.policy[(steps + 1) % self.capacity, envs],
        )

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Generator[Batch, None, None]:
        """Yield one random replay batch per encoder update."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)
