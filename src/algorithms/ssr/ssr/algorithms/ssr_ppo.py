"""Proximal policy optimization and auxiliary foothold training for SSR."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils import resolve_class, resolve_optimizer, unpad_trajectories
from tensordict import TensorDict
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import mse_loss

from ..models import FootholdImaginationModel, MultiCritic, MultiDiscriminator, SSRDecoder, SSRPolicy
from ..models.encoder_decoder import compute_representation_losses
from ..storage import AMPStorage, RolloutStorage
from ..utils import SSRSymmetry
from .foothold import build_foothold_guidance

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv

    from isaaclab.envs import ManagerBasedRLEnv


class SSRPPO:
    """Optimize the SSR actor, critics, representation, and foothold predictor."""

    def __init__(
        self,
        policy: SSRPolicy,
        critic: MultiCritic,
        storage: RolloutStorage,
        *,
        env: ManagerBasedRLEnv,
        amp_motion_files: Mapping[str, str | Path],
        feature: Any,
        terrain_discriminator_ids: Mapping[str, int],
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float | None = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        use_mixed_precision: bool = False,
        advantage_weights: tuple[float, float, float] = (1.0, 0.25, 0.2),
        representation_learning_rate: float = 5.0e-4,
        foothold_learning_rate: float = 5.0e-4,
        amp_replay_buffer_size: int = 100_000,
        amp_num_frames: int = 5,
        amp_frame_stride: int = 1,
        amp_exclude_motion_names: Sequence[str] = (),
        amp_discr_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        amp_mini_batch_size: int = 256,
        amp_gradient_penalty_coef: float = 20.0,
        amp_trunk_weight_decay: float = 1.0e-4,
        amp_head_weight_decay: float = 1.0e-4,
        amp_min_std: float = 0.2,
        use_data_augmentation: bool = True,
        use_mirror_loss: bool = True,
        mirror_loss_coeff: float = 1.0,
    ) -> None:
        """Initialize PPO and build the SSR auxiliary modules from the task and rollout shapes."""
        if policy.actor.distribution is None:
            raise ValueError("SSRPPO requires a stochastic actor distribution.")
        if num_learning_epochs < 1 or num_mini_batches < 1:
            raise ValueError("Expected a positive number of learning epochs and mini-batches.")
        if len(advantage_weights) != len(storage.reward_names):
            raise ValueError("Expected one advantage weight per critic.")
        if amp_mini_batch_size < 1:
            raise ValueError("Expected a positive AMP mini-batch size per discriminator.")
        if not math.isfinite(amp_min_std) or amp_min_std <= 0:
            raise ValueError("Expected a finite positive AMP policy standard deviation floor.")

        # PPO components
        self.env = env
        self.device = storage.device
        self.policy = policy.to(self.device)
        self.actor = self.policy.actor
        self.critic = critic.to(self.device)
        self._critic_obs_groups = tuple(
            dict.fromkeys(group for model in self.critic.critics.values() for group in model.obs_groups)
        )
        self.optimizer = resolve_optimizer(optimizer)(
            chain(self.actor.parameters(), self.critic.parameters()), lr=learning_rate
        )

        # Add storage
        self.storage = storage
        self.transition = RolloutStorage.Transition()
        self.hidden_states = self.policy.get_initial_hidden_state(storage.num_envs)

        # Symmetry uses its own recurrent state when encoding mirrored inputs.
        self.use_data_augmentation = use_data_augmentation
        self.use_mirror_loss = use_mirror_loss
        self.mirror_loss_coeff = mirror_loss_coeff
        self.symmetry = None
        self.mirrored_hidden_states = None
        if use_data_augmentation or use_mirror_loss:
            self.symmetry = SSRSymmetry.from_env(env).to(self.device)
            if use_data_augmentation and set(self._critic_obs_groups) - set(self.symmetry.observation_groups):
                raise ValueError("Symmetry data augmentation requires a mirror transform for every critic input group.")
            self.storage.enable_symmetry()
            self.mirrored_hidden_states = self.policy.get_initial_hidden_state(storage.num_envs)

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = min(num_mini_batches, storage.num_envs)
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.use_mixed_precision = use_mixed_precision

        # SSR extensions
        self.advantage_weights = self.storage.values.new_tensor(advantage_weights)
        base_height = env.cfg.observations.critic_foothold.base_height_map
        self.base_height_dim = math.prod(base_height.params["shape"])
        height_dim = storage.observations["critic_foothold"].shape[-1]
        encoder = self.policy.encoder
        self.decoder = SSRDecoder(
            encoder.proprioception_dim,
            height_dim - self.base_height_dim,
            self.base_height_dim,
            encoder.latent_head_dim,
        ).to(self.device)
        self.representation_optimizer = torch.optim.Adam(
            chain(encoder.parameters(), self.decoder.parameters(), self.policy.velocity_estimator.parameters()),
            lr=representation_learning_rate,
        )
        self.foothold_model = FootholdImaginationModel(
            storage.observations["foothold"].shape[-1], storage.actions.shape[-1]
        ).to(self.device)
        self.foothold_optimizer = torch.optim.Adam(self.foothold_model.parameters(), lr=foothold_learning_rate)
        self.foothold_guidance = build_foothold_guidance(env)

        # AMP components use the PPO learning rate with their own Adam state.
        robot = env.scene["robot"]
        self.amp_storage = AMPStorage(
            motion_files=amp_motion_files,
            feature=feature,
            joint_names=robot.joint_names,
            body_names=robot.body_names,
            terrain_column_names=env.scene.terrain.column_names,
            terrain_discriminator_ids=terrain_discriminator_ids,
            capacity=amp_replay_buffer_size,
            device=self.device,
            num_frames=amp_num_frames,
            frame_stride=amp_frame_stride,
            exclude_motion_names=amp_exclude_motion_names,
        )
        self.amp_mini_batch_size = amp_mini_batch_size
        self.amp_gradient_penalty_coef = amp_gradient_penalty_coef
        if storage.observations["amp"].shape[-1] != self.amp_storage.raw_dim:
            raise ValueError(f"Expected complete raw AMP observations with width {self.amp_storage.raw_dim}.")

        self.discriminator = MultiDiscriminator(
            self.amp_storage.observation_dim,
            len(self.amp_storage.discriminator_ids),
            self.amp_storage.num_frames,
            hidden_dims=amp_discr_hidden_dims,
        ).to(self.device)
        self.amp_normalizer = EmpiricalNormalization(self.amp_storage.observation_dim).to(self.device)
        self.amp_optimizer = torch.optim.Adam(
            [
                {
                    "params": chain.from_iterable(
                        model.trunk.parameters() for model in self.discriminator.discriminators
                    ),
                    "weight_decay": amp_trunk_weight_decay,
                    "name": "amp_trunk",
                },
                {
                    "params": chain.from_iterable(
                        model.head.parameters() for model in self.discriminator.discriminators
                    ),
                    "weight_decay": amp_head_weight_decay,
                    "name": "amp_head",
                },
            ],
            lr=self.learning_rate,
        )
        distribution = self.actor.distribution
        if hasattr(distribution, "std_range"):
            if amp_min_std > distribution.std_range[1]:
                raise ValueError("amp_min_std cannot exceed the actor distribution's maximum standard deviation.")
            distribution.std_range[0] = max(distribution.std_range[0], amp_min_std)
            distribution.log_std_range[0] = math.log(distribution.std_range[0])
            self._clamp_policy_std()

    @torch.no_grad()
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Sample actions and retain the inputs used before the environment step."""
        if self.transition.actions is not None:
            raise RuntimeError("Call process_env_step before sampling another action.")
        if self.storage.step >= self.storage.num_transitions_per_env:
            raise OverflowError("Call update before collecting more steps in a full rollout.")

        # Environment observation buffers can be reused during env.step().
        obs = obs.to(self.device).detach().clone()
        actor_obs, next_hidden_states = self.policy.get_actor_observations(obs, self.hidden_states)
        actions = self.actor(actor_obs, stochastic_output=True)

        # Sample terrain support before env.step() can reset the environment or advance its state.
        foothold_rewards = actions.new_zeros(self.storage.num_envs)
        if self.storage.step == 0:
            self.foothold_guidance.update_curriculum()
        if self.foothold_guidance.active:
            mean, std = self.foothold_model(obs["foothold"], actions)
            foothold_rewards = self.foothold_guidance.reward(obs, mean, std)

        if self.symmetry is not None:
            mirrored_obs = self.symmetry.mirror_observations(obs.select("policy", "depth"))
            mirrored_actor_obs, self.mirrored_hidden_states = self.policy.get_actor_observations(
                mirrored_obs, self.mirrored_hidden_states
            )
            self.transition.mirrored_actor_observations = mirrored_actor_obs

        self.transition.hidden_states = self.hidden_states
        self.transition.values = self.critic(obs)
        self.transition.actions_log_prob = self.actor.get_output_log_prob(actions)
        self.transition.distribution_params = self.actor.output_distribution_params
        self.transition.observations = obs
        self.transition.actor_observations = actor_obs
        self.transition.foothold_rewards = foothold_rewards
        self.transition.actions = actions.clone()
        self.hidden_states = next_hidden_states
        return actions

    @torch.no_grad()
    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        """Record one environment step and reset the completed environments' GRU states.

        Same-step autoreset supplies pre-reset observations in ``extras["final_obs"]``.
        The rollout retains those rows for foothold labels and the critics.
        """
        if self.transition.actions is None or self.transition.foothold_rewards is None:
            raise RuntimeError("Call act before processing an environment step.")
        dones = dones.to(device=self.device, dtype=torch.bool).reshape(self.storage.num_envs)
        task_rewards = rewards.to(self.device).reshape(self.storage.num_envs).clone()
        foothold_rewards = self.transition.foothold_rewards.clone()
        style_rewards = torch.zeros_like(task_rewards)
        foothold_reward_mean = foothold_rewards.mean()

        next_keys = self.storage.next_observations.keys()
        next_obs = obs.select("policy", *next_keys).to(self.device)
        if dones.any():
            final_obs = extras.get("final_obs")
            if final_obs is not None:
                next_obs = next_obs.clone()
                for key in next_keys:
                    next_obs[key][dones] = final_obs[key].to(self.device)[dones]

            # A true termination takes precedence when both end flags are set.
            if "time_outs" in extras:
                truncated = extras["time_outs"].to(device=self.device, dtype=torch.bool).reshape_as(dones)
                terminated = self.env.reset_terminated.to(self.device).reshape_as(dones)
                time_outs = truncated & dones & ~terminated
                if time_outs.any():
                    if final_obs is None:
                        raise ValueError("Expected extras['final_obs'] to bootstrap truncated environments.")
                    terminal_obs = TensorDict(
                        {group: final_obs[group] for group in self._critic_obs_groups}, batch_size=obs.batch_size
                    ).to(self.device)
                    terminal_values = self.critic(terminal_obs[time_outs])
                    task_rewards[time_outs] += self.gamma * terminal_values[:, 0]
                    foothold_rewards[time_outs] += self.gamma * terminal_values[:, 1]
                    style_rewards[time_outs] += self.gamma * terminal_values[:, 2]

        # Score the same pre-action history used by the AMP replay buffer.
        self.amp_storage.insert(self.transition.observations, dones)
        windows, discriminator_ids = self.amp_storage.get_latest_features()
        windows = self.amp_normalizer(windows)
        amp_rewards = self.discriminator.reward(windows, discriminator_ids, coefficient=1.0)
        style_rewards += amp_rewards

        # Record the transition and reset the recurrent state.
        self.transition.dones = dones
        self.transition.task_rewards = task_rewards
        self.transition.foothold_rewards = foothold_rewards
        self.transition.style_rewards = style_rewards
        self.transition.next_observations = next_obs
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.hidden_states = self.policy.reset(self.hidden_states, dones)
        if self.mirrored_hidden_states is not None:
            self.mirrored_hidden_states = self.policy.reset(self.mirrored_hidden_states, dones)
        log_key = "episode" if "episode" in extras else "log"
        extras[log_key] = {
            **extras.get(log_key, {}),
            "Reward/task": rewards.mean(),
            "Reward/foothold": foothold_reward_mean,
            "Reward/style": amp_rewards.mean(),
        }

    @torch.no_grad()
    def compute_returns(self, obs: TensorDict) -> None:
        """Compute independent GAE and return targets for the three reward channels."""
        st = self.storage
        if self.transition.actions is not None or not st.step:
            raise RuntimeError("Collect a rollout and finish its last environment step before computing returns.")

        # Compute values for the last step.
        last_values = self.critic(obs.select(*self._critic_obs_groups).to(self.device))
        steps = slice(st.step)
        rewards = torch.cat((st.task_rewards[steps], st.foothold_rewards[steps], st.style_rewards[steps]), dim=-1)

        # Compute returns and advantages.
        advantage = 0
        for step in reversed(range(st.step)):
            next_values = last_values if step == st.step - 1 else st.values[step + 1]
            next_is_not_terminal = (~st.dones[step]).float()
            delta = rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        advantages = st.returns[steps] - st.values[steps]

        # Normalize each reward channel over the rollout unless normalization is per mini-batch.
        if not self.normalize_advantage_per_mini_batch:
            advantages = (advantages - advantages.mean(dim=(0, 1))) / (
                advantages.std(dim=(0, 1), unbiased=False) + 1e-8
            )
        st.advantages[steps] = advantages

    def update(self) -> dict[str, float]:
        """Run PPO and auxiliary updates after the caller has computed returns."""
        if self.transition.actions is not None or not self.storage.step:
            raise RuntimeError("Collect a rollout and finish its last environment step before updating.")

        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_symmetry_loss = 0.0
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_amp_loss = 0.0
        mean_amp_gradient_penalty = 0.0
        amp_generator = self.amp_storage.feed_forward_generator(num_updates, self.amp_mini_batch_size)
        advantage_weights = self.advantage_weights
        if not self.foothold_guidance.active:
            advantage_weights = advantage_weights.clone()
            advantage_weights[1] = 0.0

        generator = self.storage.recurrent_mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs, obs_groups=self._critic_obs_groups
        )
        for batch in generator:
            # Normalize each reward channel, then combine the advantages for the actor.
            advantages = batch.advantages
            if self.normalize_advantage_per_mini_batch:
                advantages = (advantages - advantages.mean(dim=(0, 1))) / (
                    advantages.std(dim=(0, 1), unbiased=False) + 1e-8
                )
            advantages = (advantages * advantage_weights).sum(dim=-1)

            # Augment the environment axis while preserving the matching rollout targets.
            num_envs = batch.actions.shape[1]
            actor_obs = batch.actor_observations
            critic_obs = unpad_trajectories(batch.observations, batch.masks)
            actions = batch.actions
            old_actions_log_prob = batch.old_actions_log_prob.squeeze(-1)
            old_values = batch.values
            returns = batch.returns
            if self.use_data_augmentation:
                actor_obs = torch.cat((actor_obs, batch.mirrored_actor_observations), dim=1)
                critic_obs = torch.cat((critic_obs, self.symmetry.mirror_observations(critic_obs)), dim=1)
                actions = torch.cat((actions, self.symmetry.mirror_actions(actions)), dim=1)
                old_actions_log_prob = torch.cat((old_actions_log_prob, old_actions_log_prob), dim=1)
                old_values = torch.cat((old_values, old_values), dim=1)
                returns = torch.cat((returns, returns), dim=1)
                advantages = torch.cat((advantages, advantages), dim=1)

            # Optionally use mixed precision for the PPO forward pass and losses.
            with torch.amp.autocast(
                device_type=self.device.type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                # Recompute action log probabilities from the features used during sampling.
                self.actor(actor_obs, stochastic_output=True)
                actions_log_prob = self.actor.get_output_log_prob(actions)
                values = self.critic(critic_obs)
                distribution_params = tuple(param[:, :num_envs] for param in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:, :num_envs]

                # Compute KL divergence and adapt the learning rate.
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                        kl_mean = kl.mean()
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0.0 < kl_mean < self.desired_kl / 2.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        for param_group in chain(self.optimizer.param_groups, self.amp_optimizer.param_groups):
                            param_group["lr"] = self.learning_rate

                # Surrogate loss
                ratio = torch.exp(actions_log_prob - old_actions_log_prob)
                surrogate = -advantages * ratio
                surrogate_clipped = -advantages * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - returns).pow(2)
                    value_losses_clipped = (value_clipped - returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns - values).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                if self.use_mirror_loss:
                    action_mean = self.actor.output_mean
                    mirrored_action_mean = (
                        action_mean[:, num_envs:]
                        if self.use_data_augmentation
                        else self.actor(batch.mirrored_actor_observations)
                    )
                    symmetry_loss = self.symmetry.compute_mirror_loss(
                        action_mean[:, :num_envs].float(), mirrored_action_mean.float()
                    )
                    loss = loss + self.mirror_loss_coeff * symmetry_loss

            # Compute and apply the gradients for PPO.
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self._clamp_policy_std()

            # Update the AMP discriminator in FP32 with the same scheduled learning rate.
            policy_windows, expert_windows, discriminator_ids = next(amp_generator)
            with torch.no_grad():
                frames = torch.cat((policy_windows.flatten(0, -2), expert_windows.flatten(0, -2)))
                self.amp_normalizer.update(frames)
                policy_windows = self.amp_normalizer(policy_windows)
                expert_windows = self.amp_normalizer(expert_windows)
            policy_logits = self.discriminator(policy_windows, discriminator_ids)
            expert_logits = self.discriminator(expert_windows, discriminator_ids)
            amp_loss = 0.5 * ((expert_logits - 1.0).square().mean() + (policy_logits + 1.0).square().mean())
            amp_gradient_penalty = self.discriminator.gradient_penalty(
                expert_windows, discriminator_ids, self.amp_gradient_penalty_coef
            )
            self.amp_optimizer.zero_grad(set_to_none=True)
            (amp_loss + amp_gradient_penalty).backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
            self.amp_optimizer.step()
            mean_amp_loss += amp_loss.item()
            mean_amp_gradient_penalty += amp_gradient_penalty.item()

            # Store the losses.
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if self.use_mirror_loss:
                mean_symmetry_loss += symmetry_loss.item()

        # Train the perception modules on recurrent trajectories.
        encoder = self.policy.encoder
        mean_representation_losses = dict.fromkeys(
            ("feet_height", "base_height", "next_proprioception", "motion_kl", "velocity"), 0.0
        )
        representation_generator = self.storage.recurrent_mini_batch_generator(
            self.num_mini_batches, num_epochs=1, obs_groups=("policy", "depth", "critic_task", "critic_foothold")
        )
        for batch in representation_generator:
            obs = batch.observations
            history = obs["policy"].flatten(-2)
            latent, motion_logvar, _ = encoder(history, obs["depth"], batch.hidden_states)
            latent = unpad_trajectories(latent, batch.masks)
            motion_logvar = unpad_trajectories(motion_logvar, batch.masks)

            height_maps = unpad_trajectories(obs["critic_foothold"], batch.masks)
            base_height = height_maps[..., : self.base_height_dim]
            feet_height = height_maps[..., self.base_height_dim :]
            losses = compute_representation_losses(
                encoder,
                self.decoder,
                latent,
                motion_logvar,
                feet_height,
                base_height,
                batch.next_proprioception,
                next_proprioception_mask=~batch.dones.squeeze(-1),
            )

            history = unpad_trajectories(history, batch.masks)
            velocity_obs = TensorDict({"history": encoder.normalize_history(history)}, batch_size=history.shape[:-1])
            velocity = self.policy.velocity_estimator(velocity_obs)
            target_velocity = unpad_trajectories(obs["critic_task"][..., : velocity.shape[-1]], batch.masks)
            losses["velocity"] = mse_loss(velocity, target_velocity)

            loss = (
                losses["feet_height"]
                + 2.0 * losses["base_height"]
                + 5.0 * losses["next_proprioception"]
                + losses["motion_kl"]
                + 2.0 * losses["velocity"]
            )
            self.representation_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.representation_optimizer.step()

            for name, value in losses.items():
                mean_representation_losses[name] += value.item()

        # Train the foothold predictor on valid future contacts.
        steps = slice(self.storage.step)
        observations = self.storage.observations[steps]
        targets, valid = self.storage.compute_foothold_labels()
        num_labels = valid.sum().item()
        foothold_loss = 0.0
        if num_labels:
            # Run the predictor only for actions with at least one supervised foot.
            labeled_steps = valid.any(dim=-1)
            mean, std = self.foothold_model(
                observations["foothold"][labeled_steps], self.storage.actions[steps][labeled_steps]
            )
            valid_feet = valid[labeled_steps]
            distribution = Normal(mean[valid_feet], std[valid_feet].unsqueeze(-1))
            loss = -distribution.log_prob(targets[labeled_steps][valid_feet]).sum(dim=-1).mean()

            self.foothold_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.foothold_optimizer.step()
            foothold_loss = loss.item()

        # Update the normalizers after using all samples from the rollout.
        obs = self.storage.observations[: self.storage.step].flatten(0, 1)
        self.policy.update_normalization(obs)
        self.critic.update_normalization(obs)

        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            **{name: value / self.num_mini_batches for name, value in mean_representation_losses.items()},
            "foothold_loss": foothold_loss,
            "foothold_valid_targets": float(num_labels),
            "amp_loss": mean_amp_loss / num_updates,
            "amp_gradient_penalty": mean_amp_gradient_penalty / num_updates,
        }
        if self.use_mirror_loss:
            loss_dict["symmetry"] = mean_symmetry_loss / num_updates

        self.storage.clear()
        return loss_dict

    @torch.no_grad()
    def _clamp_policy_std(self) -> None:
        """Keep learnable Gaussian standard deviations inside the AMP floor."""
        distribution = self.actor.distribution
        if not hasattr(distribution, "std_range"):
            return
        if hasattr(distribution, "std_param"):
            distribution.std_param.clamp_(min=distribution.std_range[0])
        if hasattr(distribution, "log_std_param"):
            distribution.log_std_param.clamp_(min=distribution.log_std_range[0])

    def train_mode(self) -> None:
        """Set train mode for learnable models."""
        self.policy.train()
        self.critic.train()
        self.decoder.train()
        self.foothold_model.train()
        self.discriminator.train()
        self.amp_normalizer.train()

    def eval_mode(self) -> None:
        """Set evaluation mode for learnable models."""
        self.policy.eval()
        self.critic.eval()
        self.decoder.eval()
        self.foothold_model.eval()
        self.discriminator.eval()
        self.amp_normalizer.eval()

    def save(self) -> dict:
        """Return models and optimizer states for checkpointing by the runner."""
        return {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "encoder_state_dict": self.policy.encoder.state_dict(),
            "decoder_state_dict": self.decoder.state_dict(),
            "velocity_estimator_state_dict": self.policy.velocity_estimator.state_dict(),
            "representation_optimizer_state_dict": self.representation_optimizer.state_dict(),
            "foothold_state_dict": self.foothold_model.state_dict(),
            "foothold_optimizer_state_dict": self.foothold_optimizer.state_dict(),
            "foothold_guidance_active": self.foothold_guidance.active,
            "discriminator_state_dict": self.discriminator.state_dict(),
            "amp_discriminator_groups": tuple(self.amp_storage.discriminator_ids),
            "amp_normalizer_state_dict": self.amp_normalizer.state_dict(),
            "amp_optimizer_state_dict": self.amp_optimizer.state_dict(),
        }

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        """Load selected states and return whether the runner should restore its iteration."""
        if load_cfg is None:
            load_cfg = dict.fromkeys(("actor", "critic", "optimizer", "representation", "foothold", "iteration"), True)
            load_cfg["amp"] = "discriminator_state_dict" in loaded_dict

        if load_cfg.get("amp"):
            groups = tuple(self.amp_storage.discriminator_ids)
            if tuple(loaded_dict.get("amp_discriminator_groups", groups)) != groups:
                raise ValueError("Checkpoint AMP discriminator groups differ from the training configuration.")

        if load_cfg.get("actor"):
            self.actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
            self._clamp_policy_std()
        if load_cfg.get("critic"):
            self.critic.load_state_dict(loaded_dict["critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
        if load_cfg.get("representation"):
            self.policy.encoder.load_state_dict(loaded_dict["encoder_state_dict"], strict=strict)
            self.decoder.load_state_dict(loaded_dict["decoder_state_dict"], strict=strict)
            self.policy.velocity_estimator.load_state_dict(loaded_dict["velocity_estimator_state_dict"], strict=strict)
            if load_cfg.get("optimizer"):
                self.representation_optimizer.load_state_dict(loaded_dict["representation_optimizer_state_dict"])
        if load_cfg.get("foothold"):
            self.foothold_model.load_state_dict(loaded_dict["foothold_state_dict"], strict=strict)
            if load_cfg.get("optimizer"):
                self.foothold_optimizer.load_state_dict(loaded_dict["foothold_optimizer_state_dict"])
            self.foothold_guidance.active = loaded_dict.get("foothold_guidance_active", False)
        if load_cfg.get("amp"):
            self.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"], strict=strict)
            self.amp_normalizer.load_state_dict(loaded_dict["amp_normalizer_state_dict"], strict=strict)
            if load_cfg.get("optimizer"):
                amp_optimizer_state = loaded_dict["amp_optimizer_state_dict"]
                if len(amp_optimizer_state["param_groups"]) == 1:
                    # Earlier SSR checkpoints stored trunk and head parameters in one group.
                    old_group = amp_optimizer_state["param_groups"][0]
                    parameter_ids = dict(zip(self.discriminator.parameters(), old_group["params"], strict=True))
                    amp_optimizer_state = {
                        "state": amp_optimizer_state["state"],
                        "param_groups": [
                            {
                                **old_group,
                                "params": [parameter_ids[param] for param in group["params"]],
                                "name": group["name"],
                                "weight_decay": group["weight_decay"],
                            }
                            for group in self.amp_optimizer.param_groups
                        ],
                    }
                self.amp_optimizer.load_state_dict(amp_optimizer_state)
        if load_cfg.get("optimizer"):
            for param_group in self.amp_optimizer.param_groups:
                param_group["lr"] = self.learning_rate

        return load_cfg.get("iteration", False)

    def get_policy(self) -> SSRPolicy:
        """Return the recurrent policy, including the encoder and velocity estimator."""
        return self.policy

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> SSRPPO:
        """Construct SSR models and storage for the RSL-RL on-policy runner."""
        algorithm_class, algorithm_cfg = resolve_class(cfg["algorithm"])
        policy_class, policy_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])
        if cfg.get("multi_gpu") or cfg.get("torch_compile_mode"):
            raise ValueError("The SSR training entry currently supports one device with eager model execution.")
        if any(algorithm_cfg.pop(name, None) for name in ("rnd_cfg", "symmetry_cfg", "share_cnn_encoders")):
            raise ValueError("Use the SSR algorithm's own symmetry settings and independent models.")

        obs = obs.to(device)
        policy = policy_class(obs, env.num_actions, **policy_cfg).to(device)
        critic = critic_class(
            obs,
            cfg["obs_groups"],
            hidden_dims=critic_cfg["hidden_dims"],
            activation=critic_cfg["activation"],
            obs_normalization=critic_cfg["obs_normalization"],
        )
        with torch.no_grad():
            actor_obs, _ = policy.get_actor_observations(obs)
        storage = RolloutStorage(env.num_envs, cfg["num_steps_per_env"], obs, actor_obs, (env.num_actions,), device)
        return algorithm_class(policy, critic, storage, env=env.unwrapped, **algorithm_cfg)
