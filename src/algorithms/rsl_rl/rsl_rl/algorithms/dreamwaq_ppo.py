"""DreamWaQ with asymmetric PPO and a separately optimized context estimator."""

from __future__ import annotations

import torch
from pathlib import Path
from tensordict import TensorDict
from torch import nn
from typing import Any

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import DreamWaQVAE, MLPModel
from rsl_rl.storage import DreamWaQStorage, RolloutStorage
from rsl_rl.utils import reduce_gradients_in_buckets, resolve_class, resolve_optimizer


class DreamWaQPPO(PPO):
    """Train the actor on rollout contexts and CENet on same-episode observation pairs."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        encoder_cfg: dict,
        adaptive_bootstrap: bool = True,
        bootstrap_min_coverage: float = 0.5,
        bootstrap_ramp_steps: int = 50,
        encoder_replay_buffer_size: int | None = None,
        **ppo_cfg: Any,
    ) -> None:
        """Build the context estimator independently of the actor and critic."""
        super().__init__(actor, critic, storage, **ppo_cfg)
        encoder_class, params = resolve_class(encoder_cfg)
        strike = params.pop("strike")
        encoder_lr = params.pop("learning_rate", 1e-3)
        obs = storage.observations[0]
        self.encoder: DreamWaQVAE = encoder_class(policy_dim=obs["policy"].shape[-1], **params).to(self.device)
        if encoder_replay_buffer_size is None:
            encoder_replay_buffer_size = max(2 * storage.num_transitions_per_env, (self.encoder.frame - 1) * strike + 2)
        self.encoder_replay_buffer = DreamWaQStorage(
            num_envs=storage.num_envs,
            observation_dim=obs["policy"].shape[-1],
            capacity=encoder_replay_buffer_size,
            device=self.device,
            frame=self.encoder.frame,
            strike=strike,
        )
        self.encoder_optimizer = resolve_optimizer(ppo_cfg.get("optimizer", "adam"))(
            self.encoder.parameters(), lr=encoder_lr
        )
        self.policy = _DreamWaQPolicy(actor, self.encoder, strike)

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
        history = self.policy.append_history(obs["policy"])
        context = self.encoder(history)
        if self.adaptive_bootstrap:
            use_estimate = torch.rand_like(context[:, :1]) < self.boot_probability
            context[:, :3] = torch.where(use_estimate, context[:, :3], obs["decoder_velocity"])
        return super().act(obs.copy().set("context", context))

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Accumulate episode returns and reset finished histories."""
        done = dones.view(-1).bool()
        if self.adaptive_bootstrap:
            self.episode_returns.add_(rewards.view(-1))
            self.last_returns.copy_(torch.where(done, self.episode_returns, self.last_returns))
            self.episode_lengths.add_(1)
            self.last_lengths.copy_(torch.where(done, self.episode_lengths, self.last_lengths))
            self.episode_lengths.masked_fill_(done, 0)
            self.episode_returns.masked_fill_(done, 0)
        self.policy.reset(done)
        super().process_env_step(obs, rewards, dones, extras)

    def update(self) -> dict[str, float]:
        """Use fresh transitions for PPO and replay complete windows for the estimator."""
        observations = self.storage.observations[: self.storage.step]
        self.encoder_replay_buffer.insert(observations, self.storage.dones[: self.storage.step])
        losses = super().update()
        if self.adaptive_bootstrap:
            self._update_boot_probability()
            losses["boot_probability"] = self.boot_probability.item()
        self.encoder.update_normalization(observations["policy"])
        losses.update(self._update_encoder())
        losses["encoder_replay_size"] = float(self.encoder_replay_buffer.num_samples)
        return losses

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

    def _update_encoder(self) -> dict[str, float]:
        """Optimize velocity, reconstruction and latent KL independently of PPO's adaptive LR."""
        replay = self.encoder_replay_buffer
        size = replay.num_samples
        if self.is_multi_gpu:
            # Every rank must participate in the same gradient reductions.
            count = torch.tensor(size, device=self.device)
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN)
            size = count.item()
        if not size:
            return {"autoencoder": 0.0}

        num_updates = self.num_learning_epochs * self.num_mini_batches
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        totals: dict[str, torch.Tensor] = {}
        for batch in replay.feed_forward_generator(num_updates, batch_size):
            terms, metrics = self.encoder.compute_losses(batch)
            loss = sum(terms.values())
            self.encoder_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.is_multi_gpu:
                reduce_gradients_in_buckets(self.encoder.parameters(), self.gpu_world_size, self.grad_reduce_bucket_mb)
            nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm)
            self.encoder_optimizer.step()
            for name, term in {**terms, **metrics, "autoencoder": loss}.items():
                totals[name] = totals.get(name, 0) + term.detach()
        return {name: total.item() / num_updates for name, total in totals.items()}

    def train_mode(self) -> None:
        """Enable training for PPO and the estimator."""
        super().train_mode()
        self.policy.train()

    def eval_mode(self) -> None:
        """Start blind inference with a fresh history."""
        super().eval_mode()
        self.policy.eval()
        self.policy.reset()

    def get_policy(self) -> _DreamWaQPolicy:
        """Expose deterministic blind inference and the standalone actor export."""
        return self.policy

    def save(self) -> dict:
        """Include the estimator, its optimizer and the current AdaBoot probability."""
        return {
            **super().save(),
            "encoder_state_dict": self.encoder.state_dict(),
            "encoder_optimizer_state_dict": self.encoder_optimizer.state_dict(),
            "boot_probability": self.boot_probability.clone(),
        }

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Restore the context estimator together with the actor by default."""
        iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("encoder", load_cfg.get("actor")):
            self.encoder.load_state_dict(loaded_dict["encoder_state_dict"], strict=strict)
            self.policy.reset()
            if self.adaptive_bootstrap:
                self.boot_probability.copy_(loaded_dict["boot_probability"])
        if load_cfg is None or load_cfg.get("optimizer"):
            self.encoder_optimizer.load_state_dict(loaded_dict["encoder_optimizer_state_dict"])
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
        context = obs["policy"].new_zeros(env.num_envs, 3 + cfg["encoder"]["latent_dim"])
        cfg = {
            **cfg,
            "algorithm": {**cfg["algorithm"], "encoder_cfg": cfg["encoder"]},
            "obs_groups": {**cfg["obs_groups"], "actor": ["policy", "context"]},
        }
        algorithm = PPO.construct_algorithm(obs.copy().set("context", context), env, cfg, device)
        # Isaac Lab Play sets log_dir to the checkpoint directory before building the runner.
        log_dir = getattr(env.cfg, "log_dir", None)
        if log_dir is not None:
            algorithm.policy.export_dir = Path(log_dir) / "exported"
        return algorithm


class _DreamWaQPolicy(nn.Module):
    """Maintain online observation history for rollout collection and blind inference."""

    is_recurrent = False

    def __init__(self, actor: MLPModel, encoder: DreamWaQVAE, strike: int) -> None:
        super().__init__()
        self.actor = actor
        self.encoder = encoder
        self.strike = strike
        self.window = 1 + (encoder.frame - 1) * strike
        self.export_dir: Path | None = None
        self.register_buffer("history", None, persistent=False)
        self.register_buffer("reset_mask", None, persistent=False)

    def append_history(self, policy: torch.Tensor) -> torch.Tensor:
        """Repeat the first observation after reset and return the newest frame first."""
        current = policy.unsqueeze(1)
        if self.history is None:
            self.history = current.expand(-1, self.window, -1).clone()
        else:
            self.history = torch.cat((current, self.history[:, :-1]), dim=1)
            if self.reset_mask is not None:
                self.history = torch.where(self.reset_mask[:, None, None], current, self.history)
                self.reset_mask = None
        return self.history[:, :: self.strike]

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            self.history = None
            self.reset_mask = None
        else:
            self.reset_mask = dones.view(-1).bool().clone()

    def forward(self, obs: TensorDict) -> torch.Tensor:
        """Use posterior means for deterministic inference without privileged observations."""
        context, _ = self.encoder.encode(self.append_history(obs["policy"]))
        return self.actor(obs.copy().set("context", context))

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
