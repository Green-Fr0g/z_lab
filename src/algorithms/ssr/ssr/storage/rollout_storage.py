"""Store SSR transitions and batch trajectories across episode boundaries."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass

import torch
from rsl_rl.utils import split_and_pad_trajectories
from tensordict import TensorDict

from ..models.multi_critic import MultiCritic
from .foothold import foothold_labels


class RolloutStorage:
    """Store time-major rollout data for PPO and auxiliary updates."""

    @dataclass(kw_only=True)
    class Transition:
        """One vectorized transition from the environment.

        Fill the pre-action fields while sampling actions, then fill rewards,
        dones, and next observations after the environment step. Supply rewards
        after any time-out bootstrapping applied by the algorithm.
        """

        observations: TensorDict | None = None
        actions: torch.Tensor | None = None
        dones: torch.Tensor | None = None
        values: torch.Tensor | None = None
        actions_log_prob: torch.Tensor | None = None
        distribution_params: tuple[torch.Tensor, ...] | None = None
        hidden_states: torch.Tensor | None = None

        # SSR extensions
        task_rewards: torch.Tensor | None = None
        foothold_rewards: torch.Tensor | None = None
        style_rewards: torch.Tensor | None = None
        actor_observations: TensorDict | None = None
        next_observations: TensorDict | None = None
        """Post-action observations with done rows supplied from pre-reset ``final_obs``."""
        mirrored_actor_observations: TensorDict | None = None

        def clear(self) -> None:
            """Reset the transition fields for the next environment step."""
            self.__init__()

    @dataclass(kw_only=True)
    class Batch:
        """Use masks and initial states with padded observations for GRU replay.

        Other fields keep their original (time, environment) axes. Use
        ``rsl_rl.utils.unpad_trajectories`` to align replayed features with them.
        The stored actor inputs preserve the features used when sampling actions.
        Next proprioception targets are valid where ``~dones``. Next observations
        contain the foothold labels and each critic's observation group.
        """

        observations: TensorDict
        actions: torch.Tensor
        values: torch.Tensor
        advantages: torch.Tensor
        """Advantage estimates in the same reward channel order as values."""
        returns: torch.Tensor
        """Critic targets in the same reward channel order as values."""
        old_actions_log_prob: torch.Tensor
        old_distribution_params: tuple[torch.Tensor, ...]
        hidden_states: torch.Tensor
        masks: torch.Tensor
        dones: torch.Tensor

        # SSR extensions
        actor_observations: TensorDict
        next_observations: TensorDict
        next_proprioception: torch.Tensor
        mirrored_actor_observations: TensorDict | None = None

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actor_obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        device: str | torch.device = "cpu",
    ) -> None:
        """Allocate rollout buffers using one-step environment and actor observations."""
        if num_envs < 1 or num_transitions_per_env < 1:
            raise ValueError("Expected a positive number of environments and rollout steps.")
        if obs.batch_size != (num_envs,) or actor_obs.batch_size != (num_envs,):
            raise ValueError("Expected sample observations with one batch axis of size num_envs.")

        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env
        self.device = torch.device(device)
        self.step = 0
        batch_size = (num_transitions_per_env, num_envs)
        self.observations = TensorDict(
            {
                key: torch.zeros(num_transitions_per_env, *value.shape, dtype=value.dtype, device=self.device)
                for key, value in obs.items()
            },
            batch_size=batch_size,
            device=self.device,
        )
        self.actions = torch.zeros(*batch_size, *actions_shape, device=self.device)
        self.dones = torch.zeros(*batch_size, 1, dtype=torch.bool, device=self.device)
        self.values = torch.zeros(*batch_size, len(self.reward_names), device=self.device)
        self.advantages = torch.zeros_like(self.values)
        self.returns = torch.zeros_like(self.values)
        """Return targets written by the algorithm after collecting the rollout."""
        self.actions_log_prob = torch.zeros(*batch_size, 1, device=self.device)
        self.distribution_params: tuple[torch.Tensor, ...] | None = None
        self.saved_hidden_states: torch.Tensor | None = None

        # SSR extensions
        self.task_rewards = torch.zeros(*batch_size, 1, device=self.device)
        self.foothold_rewards = torch.zeros_like(self.task_rewards)
        self.style_rewards = torch.zeros_like(self.task_rewards)
        self.actor_observations = TensorDict(
            {
                key: torch.zeros(num_transitions_per_env, *value.shape, dtype=value.dtype, device=self.device)
                for key, value in actor_obs.items()
            },
            batch_size=batch_size,
            device=self.device,
        )
        self.next_observations = TensorDict(
            {
                key: torch.zeros(num_transitions_per_env, *value.shape, dtype=value.dtype, device=self.device)
                for key, value in obs.select("foothold_label", *self.reward_names).items()
            },
            batch_size=batch_size,
            device=self.device,
        )
        self.next_proprioception = obs["policy"].new_zeros(*batch_size, obs["policy"].shape[-1], device=self.device)
        self.mirrored_actor_observations: TensorDict | None = None

    def enable_symmetry(self) -> None:
        """Allocate a buffer for actor features collected with mirrored GRU states."""
        if self.step:
            raise RuntimeError("Enable symmetry before collecting a rollout.")
        self.mirrored_actor_observations = torch.empty_like(self.actor_observations)

    @torch.no_grad()
    def add_transition(self, transition: Transition) -> None:
        """Copy the transition and advance the write cursor."""
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Call clear() before adding transitions to a full rollout.")
        missing = [
            name
            for name, value in vars(transition).items()
            if value is None and (name != "mirrored_actor_observations" or self.mirrored_actor_observations is not None)
        ]
        if missing:
            raise ValueError(f"Incomplete rollout transition. Missing fields: {', '.join(missing)}.")

        step = self.step
        dones = transition.dones.reshape(self.num_envs, 1).bool()
        expected_actions_shape = self.actions.shape[1:]
        if transition.actions.shape != expected_actions_shape:
            raise ValueError(
                f"Expected actions of shape {tuple(expected_actions_shape)}, got {tuple(transition.actions.shape)}."
            )
        if transition.values.shape != self.values.shape[1:]:
            raise ValueError(f"Expected values of shape (num_envs, {len(self.reward_names)}).")
        state = transition.hidden_states
        if state.ndim != 3 or state.shape[1] != self.num_envs:
            raise ValueError("Expected GRU states shaped (layers, num_envs, hidden_size).")
        if self.saved_hidden_states is not None and state.shape != self.saved_hidden_states.shape[1:]:
            raise ValueError("The GRU state shape must stay constant across rollout steps.")

        self.observations[step].copy_(transition.observations)
        self.actions[step].copy_(transition.actions)
        self.dones[step].copy_(dones)
        self.values[step].copy_(transition.values)
        self.actions_log_prob[step].copy_(transition.actions_log_prob.reshape(self.num_envs, 1))

        if self.distribution_params is None:
            self.distribution_params = tuple(
                parameter.new_empty(self.num_transitions_per_env, *parameter.shape, device=self.device)
                for parameter in transition.distribution_params
            )
        for buffer, parameter in zip(self.distribution_params, transition.distribution_params, strict=True):
            buffer[step].copy_(parameter)

        if self.saved_hidden_states is None:
            self.saved_hidden_states = state.new_empty(self.num_transitions_per_env, *state.shape, device=self.device)
        self.saved_hidden_states[step].copy_(state)

        # SSR extensions
        self.task_rewards[step].copy_(transition.task_rewards.reshape(self.num_envs, 1))
        self.foothold_rewards[step].copy_(transition.foothold_rewards.reshape(self.num_envs, 1))
        self.style_rewards[step].copy_(transition.style_rewards.reshape(self.num_envs, 1))
        self.actor_observations[step].copy_(transition.actor_observations)
        self.next_observations[step].copy_(transition.next_observations.select(*self.next_observations.keys()))
        # final_obs does not append to observation histories in Isaac Lab.
        next_frame = transition.next_observations["policy"][:, -1, :]
        self.next_proprioception[step].copy_(next_frame.masked_fill(dones, 0.0))
        if self.mirrored_actor_observations is not None:
            self.mirrored_actor_observations[step].copy_(transition.mirrored_actor_observations)

        self.step += 1

    def clear(self) -> None:
        """Reset the write cursor for the next rollout."""
        self.step = 0

    def recurrent_mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8, *, obs_groups: Sequence[str] | None = None
    ) -> Generator[Batch, None, None]:
        """Yield trajectory mini-batches, optionally padding only the requested observation groups."""
        if not 1 <= num_mini_batches <= self.num_envs or num_epochs < 1:
            raise ValueError("Expected 1 to num_envs mini-batches and at least one epoch.")
        if not self.step or self.saved_hidden_states is None or self.distribution_params is None:
            raise ValueError("Collect transitions before requesting recurrent mini-batches.")

        steps = slice(self.step)
        observations = self.observations if obs_groups is None else self.observations.select(*obs_groups)
        mini_batch_size, remainder = divmod(self.num_envs, num_mini_batches)
        dones = self.dones[steps]
        last_was_done = torch.zeros_like(dones.squeeze(-1), dtype=torch.bool)
        last_was_done[1:] = dones[:-1, :, 0]
        last_was_done[0] = True

        for _ep in range(num_epochs):
            start = 0
            for i in range(num_mini_batches):
                # Select the environment indices for the mini-batch.
                stop = start + mini_batch_size + (i < remainder)
                dones_batch = dones[:, start:stop]

                # Pad trajectories for this mini-batch to limit peak memory use.
                padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(
                    observations[steps, start:stop], dones_batch
                )

                # Select initial GRU states in environment-major trajectory order.
                hidden_state_batch = (
                    self.saved_hidden_states[steps, :, start:stop]
                    .permute(2, 0, 1, 3)[last_was_done[:, start:stop].T]
                    .transpose(0, 1)
                    .contiguous()
                )
                mirrored_actor_obs = self.mirrored_actor_observations
                if mirrored_actor_obs is not None:
                    mirrored_actor_obs = mirrored_actor_obs[steps, start:stop]

                # Yield the mini-batch.
                yield RolloutStorage.Batch(
                    observations=padded_obs_trajectories,
                    actions=self.actions[steps, start:stop],
                    values=self.values[steps, start:stop],
                    advantages=self.advantages[steps, start:stop],
                    returns=self.returns[steps, start:stop],
                    old_actions_log_prob=self.actions_log_prob[steps, start:stop],
                    old_distribution_params=tuple(p[steps, start:stop] for p in self.distribution_params),
                    hidden_states=hidden_state_batch,
                    masks=trajectory_masks,
                    dones=dones_batch,
                    # SSR extensions
                    actor_observations=self.actor_observations[steps, start:stop],
                    next_observations=self.next_observations[steps, start:stop],
                    next_proprioception=self.next_proprioception[steps, start:stop],
                    mirrored_actor_observations=mirrored_actor_obs,
                )

                start = stop

    def compute_foothold_labels(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return base-frame targets and per-foot masks for the collected actions."""
        steps = slice(self.step)
        return foothold_labels(
            self.observations["foothold_label"][steps],
            self.next_observations["foothold_label"][steps],
            self.dones[steps],
        )

    reward_names = MultiCritic.critic_names
