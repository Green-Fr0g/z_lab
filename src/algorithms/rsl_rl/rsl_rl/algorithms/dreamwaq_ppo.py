"""DreamWaQ with asymmetric PPO and joint context estimation."""

from __future__ import annotations

import torch
from pathlib import Path
from tensordict import TensorDict
from torch import nn
from typing import Any

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import DreamWaQVAE, MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import reduce_gradients_in_buckets, resolve_class


class DreamWaQPPO(PPO):
    """Optimize the policy and context estimator on the same rollout."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        encoder_cfg: dict,
        adaptive_bootstrap: bool = True,
        bootstrap_min_coverage: float = 0.5,
        bootstrap_ramp_steps: int = 50,
        **ppo_cfg: Any,
    ) -> None:
        """Add the estimator to the PPO optimizer and its adaptive learning rate schedule."""
        super().__init__(actor, critic, storage, **ppo_cfg)
        encoder_class, params = resolve_class(encoder_cfg)
        if self.rnd or self.symmetry or self.actor.is_recurrent or self.critic.is_recurrent or self.use_mixed_precision:
            raise ValueError("DreamWaQ requires feedforward FP32 PPO without RND or symmetry.")
        history_shape = tuple(storage.observations["encoder"].shape[-2:])
        self.encoder: DreamWaQVAE = encoder_class(history_shape=history_shape, **params).to(self.device)
        self.optimizer.add_param_group({"params": self.encoder.parameters()})
        self.policy = _DreamWaQPolicy(actor, self.encoder)

        # Keep the latest completed return per environment, including episodes spanning rollouts.
        if not 0 <= bootstrap_min_coverage <= 1 or bootstrap_ramp_steps < 1:
            raise ValueError("AdaBoot requires coverage in [0, 1] and a positive ramp length.")
        self.adaptive_bootstrap = adaptive_bootstrap
        self.bootstrap_min_coverage = bootstrap_min_coverage
        self.bootstrap_ramp_steps = bootstrap_ramp_steps
        self.episode_returns = torch.zeros(storage.num_envs, device=self.device)
        self.last_returns = torch.zeros_like(self.episode_returns)
        self.episode_lengths = torch.zeros_like(self.episode_returns)
        self.last_lengths = torch.zeros_like(self.episode_returns)
        self.boot_probability = torch.tensor(0.0 if adaptive_bootstrap else 1.0, device=self.device)

    @torch.no_grad()
    def act(self, obs: TensorDict) -> torch.Tensor:
        """Cache the exact sampled context used to compute the behavior log probability."""
        history = obs["policy"]
        noise = torch.randn(history.shape[0], self.encoder.latent_dim, device=history.device, dtype=history.dtype)
        context = self.encoder(history, stochastic_output=True, noise=noise)
        use_estimate = torch.rand_like(context[:, :1]) < self.boot_probability
        rollout = obs.copy()
        rollout["policy"] = history[:, -1]
        rollout["encoder"] = history
        rollout["noise"] = noise
        rollout["use_estimate"] = use_estimate
        rollout["context"] = self._apply_bootstrap(rollout, context)
        return super().act(rollout)

    @staticmethod
    def _apply_bootstrap(obs: TensorDict, context: torch.Tensor) -> torch.Tensor:
        """Select the actor velocity without replacing the estimate used for supervision."""
        velocity = torch.where(obs["use_estimate"], context[:, :3], obs["decoder_velocity"])
        return torch.cat((velocity, context[:, 3:]), dim=-1)

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Attach the real successor before PPO writes the transition to storage."""
        done = dones.view(-1).bool()
        if self.adaptive_bootstrap:
            self.episode_returns.add_(rewards.view(-1))
            self.last_returns.copy_(torch.where(done, self.episode_returns, self.last_returns))
            self.episode_lengths.add_(1)
            self.last_lengths.copy_(torch.where(done, self.episode_lengths, self.last_lengths))
            self.episode_lengths.masked_fill_(done, 0)
            self.episode_returns.masked_fill_(done, 0)
        self.transition.observations["next_policy"] = obs["policy"][:, -1]
        self.transition.observations["valid"] = ~done[:, None]
        super().process_env_step(obs, rewards, dones, extras)

    @torch.no_grad()
    def _update_boot_probability(self) -> None:
        """Limit Eq. (8) when similar returns come from short or unsuccessful episodes."""
        returns = self.last_returns
        lengths = self.last_lengths
        stats = torch.stack(((lengths > 0).sum(), returns.sum(), returns.square().sum(), lengths.sum()))
        num_envs = returns.numel()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(stats)
            num_envs *= self.gpu_world_size
        count, total, squares, steps = stats.unbind()
        divisor = count.clamp_min(1)
        mean = total / divisor
        variance = (squares / divisor - mean.square()).clamp_min(0)
        cv = variance.sqrt() / mean.clamp_min(1e-8)
        cap = steps / divisor / self.bootstrap_ramp_steps
        probability = torch.where(mean > 0, torch.minimum(1 - cv.tanh(), cap), 0.0)
        ready = count >= max(2, num_envs * self.bootstrap_min_coverage)
        self.boot_probability.copy_(torch.where(ready, probability, self.boot_probability))

    def update(self) -> dict[str, float]:
        """Optimize PPO and estimator losses together on the same shuffled rollout."""
        storage = self.storage
        rollout = storage.observations
        totals: dict[str, torch.Tensor] = {}
        for batch in storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            obs = batch.observations
            context, mean, logvar = self.encoder(
                obs["encoder"], stochastic_output=True, noise=obs["noise"], return_posterior=True
            )
            obs["context"] = self._apply_bootstrap(obs, context)
            self.actor(obs, stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(batch.actions)
            entropy = self.actor.output_entropy.mean()
            values = self.critic(obs)
            distribution_params = self.actor.output_distribution_params

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            advantages = batch.advantages.flatten()
            if self.normalize_advantage_per_mini_batch:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            ratio = (log_prob.flatten() - batch.old_actions_log_prob.flatten()).exp()
            clipped = ratio.clamp(1 - self.clip_param, 1 + self.clip_param)
            surrogate = torch.maximum(-advantages * ratio, -advantages * clipped).mean()
            error = (values - batch.returns).square()
            if self.use_clipped_value_loss:
                clipped_values = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                error = torch.maximum(error, (clipped_values - batch.returns).square())
            value = error.mean()
            loss = surrogate + self.value_loss_coef * value - self.entropy_coef * entropy

            # Terminal rows still train PPO, but the auto-reset observation belongs to a new episode.
            keep = obs["valid"].squeeze(-1)
            metrics = {"surrogate": surrogate, "entropy": entropy, "value": value}
            if keep.any():
                terms = self.encoder.compute_losses(
                    context[keep, :3], mean[keep], logvar[keep], obs["decoder_velocity"][keep], obs["next_policy"][keep]
                )
                autoencoder = sum(terms.values())
                loss = loss + autoencoder
                metrics.update(terms, autoencoder=autoencoder)
            elif self.is_multi_gpu:
                # Keep decoder gradient buckets aligned when only another rank has valid pairs.
                loss = loss + sum(p.sum() * 0 for p in self.encoder.decoder.parameters())
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
                reduce_gradients_in_buckets(self.encoder.parameters(), self.gpu_world_size, self.grad_reduce_bucket_mb)
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            for name, term in metrics.items():
                totals[name] = totals.get(name, 0) + term.detach()

        self.encoder.update_normalization(rollout["policy"])
        self.actor.update_normalization(rollout.flatten(0, 1))
        self.critic.update_normalization(rollout.flatten(0, 1))
        storage.clear()
        count = self.num_learning_epochs * self.num_mini_batches
        result = {name: total.item() / count for name, total in totals.items()}
        result.setdefault("autoencoder", 0.0)
        if self.adaptive_bootstrap:
            self._update_boot_probability()
            result["boot_probability"] = self.boot_probability.item()
        return result

    def train_mode(self) -> None:
        """Enable training for PPO and the estimator."""
        super().train_mode()
        self.policy.train()

    def eval_mode(self) -> None:
        """Use deterministic context for blind inference."""
        super().eval_mode()
        self.policy.eval()

    def get_policy(self) -> _DreamWaQPolicy:
        """Expose deterministic blind inference and the standalone actor export."""
        return self.policy

    def save(self) -> dict:
        """Include the estimator, its optimizer and the current AdaBoot probability."""
        return {
            **super().save(),
            "encoder_state_dict": self.encoder.state_dict(),
            "boot_probability": self.boot_probability.clone(),
        }

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Restore the context estimator together with the actor by default."""
        iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("encoder", load_cfg.get("actor")):
            self.encoder.load_state_dict(loaded_dict["encoder_state_dict"], strict=strict)
            if self.adaptive_bootstrap:
                self.boot_probability.copy_(loaded_dict["boot_probability"])
        return iteration

    def broadcast_parameters(self) -> None:
        """Synchronize the estimator alongside PPO parameters."""
        super().broadcast_parameters()
        for tensor in self.encoder.state_dict().values():
            torch.distributed.broadcast(tensor, src=0)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> DreamWaQPPO:
        """Extend only the actor input with [velocity, z] before invoking the RSL-RL factory."""
        if cfg["obs_groups"]["actor"] != ["policy"] or obs["decoder_velocity"].shape != (env.num_envs, 3):
            raise ValueError("DreamWaQ requires policy observations and three-dimensional decoder_velocity.")
        history = obs["policy"]
        if history.ndim != 3:
            raise ValueError("DreamWaQ expects policy observations shaped (num_envs, history_length, policy_dim).")
        current = history[:, -1]
        rollout = obs.copy()
        rollout["policy"] = current
        rollout["encoder"] = history
        rollout["next_policy"] = torch.zeros_like(current)
        rollout["context"] = current.new_zeros(env.num_envs, 3 + cfg["encoder"]["latent_dim"])
        rollout["noise"] = current.new_zeros(env.num_envs, cfg["encoder"]["latent_dim"])
        rollout["use_estimate"] = current.new_zeros(env.num_envs, 1, dtype=torch.bool)
        rollout["valid"] = torch.zeros_like(rollout["use_estimate"])
        cfg = {
            **cfg,
            "algorithm": {**cfg["algorithm"], "encoder_cfg": cfg["encoder"]},
            "obs_groups": {**cfg["obs_groups"], "actor": ["policy", "context"]},
        }
        algorithm = PPO.construct_algorithm(rollout, env, cfg, device)
        # Isaac Lab Play sets log_dir to the checkpoint directory before building the runner.
        log_dir = getattr(env.cfg, "log_dir", None)
        if log_dir is not None:
            algorithm.policy.export_dir = Path(log_dir) / "exported"
        return algorithm


class _DreamWaQPolicy(nn.Module):
    """Run a blind actor using the history maintained by the task."""

    is_recurrent = False

    def __init__(self, actor: MLPModel, encoder: DreamWaQVAE) -> None:
        super().__init__()
        self.actor = actor
        self.encoder = encoder
        self.export_dir: Path | None = None

    def reset(self, dones: torch.Tensor | None = None) -> None:
        """Reset the actor. The task resets its own observation history."""
        self.actor.reset(dones)

    def forward(self, obs: TensorDict) -> torch.Tensor:
        """Use the latest frame and the deterministic context without privileged observations."""
        history = obs["policy"]
        return self.actor(obs.copy().set("policy", history[:, -1]).set("context", self.encoder(history)))

    @property
    def output_std(self) -> torch.Tensor:
        return self.actor.output_std

    def as_jit(self) -> nn.Module:
        if self.export_dir is not None:
            self.encoder.export_encoder_to_jit(self.export_dir)
        return self.actor.as_jit()

    def as_onnx(self, verbose: bool) -> nn.Module:
        if self.export_dir is not None:
            self.encoder.export_encoder_to_onnx(self.export_dir, verbose)
        return self.actor.as_onnx(verbose)
