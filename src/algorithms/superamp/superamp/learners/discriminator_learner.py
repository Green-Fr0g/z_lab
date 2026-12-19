"""Least-squares AMP discriminator training and differentiable reward evaluation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from ..models.discriminator import Discriminator
from ..models.networks import _StableEmpiricalNormalization
from .cuda_graph import CapturedUpdate, graph_state
from .optimizer import optimize_step

if TYPE_CHECKING:
    from ..amp import AMPFeatures
    from ..storage import AMPReplayBuffer, ExpertTransitions


@dataclass
class DiscriminatorLearnerCfg:
    """AMP network, optimization, and reward settings."""

    hidden_dims: tuple[int, ...] = (1024, 512, 256)
    learning_rate: float = 1e-3
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    gradient_penalty: float = 10.0
    trunk_weight_decay: float = 1e-3
    head_weight_decay: float = 0.1
    reward_coef: float = 0.1
    task_coef: float = 0.75
    num_frames: int = 2
    frame_stride: int = 1
    max_grad_norm: float = 1.0


class DiscriminatorLearner:
    """Fit an AMP discriminator on expert and simulator observation windows."""

    def __init__(
        self, amp_features: AMPFeatures, cfg: DiscriminatorLearnerCfg, device: str | torch.device = "cpu"
    ) -> None:
        observation_dim = amp_features.observation_dim
        self.amp_features = amp_features
        self.raw_dim = amp_features.raw_dim
        if (
            min(observation_dim, self.raw_dim, cfg.num_steps_per_env, cfg.num_learning_epochs, cfg.num_mini_batches)
            <= 0
        ):
            raise ValueError("Observation width, batch size, and batch count must be positive")
        if not 0.0 <= cfg.task_coef <= 1.0:
            raise ValueError("task_coef must be in [0, 1]")
        if cfg.num_frames < 2 or cfg.frame_stride < 1:
            raise ValueError("AMP windows require num_frames >= 2 and frame_stride >= 1")
        if cfg.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        self.cfg = cfg
        self.device = torch.device(device)
        self.discriminator = Discriminator(observation_dim, cfg.num_frames, cfg.hidden_dims).to(self.device)
        self.normalizer = _StableEmpiricalNormalization(shape=observation_dim).to(self.device)
        groups = [
            {"params": self.discriminator.trunk.parameters(), "weight_decay": cfg.trunk_weight_decay},
            {"params": self.discriminator.head.parameters(), "weight_decay": cfg.head_weight_decay},
        ]
        if self.device.type == "cuda":
            optimizer = torch.optim.Adam(
                groups,
                lr=torch.tensor(cfg.learning_rate, device=self.device),
                fused=True,
                capturable=True,
            )
        else:
            optimizer = torch.optim.Adam(groups, lr=cfg.learning_rate)
        self._parameters = list(self.discriminator.parameters())
        self.optimizers = [optimizer]
        self._score = torch.compile(self.discriminator) if self.device.type == "cuda" else self.discriminator
        self._captured_shape: torch.Size | None = None
        self._captured_update = CapturedUpdate(self._update_from, self._graph_state)
        for registered_optimizer in self.optimizers:
            registered_optimizer.register_load_state_dict_post_hook(self._reset_captured_update)

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Primary discriminator optimizer."""
        return self.optimizers[0]

    def update(
        self, expert: ExpertTransitions, policy: AMPReplayBuffer, batch_size: int, num_batches: int
    ) -> dict[str, torch.Tensor]:
        """Update the discriminator and input statistics from expert and simulator batches."""
        width = self.discriminator.observation_dim
        if expert.raw_dim != self.raw_dim or policy.raw_dim != self.raw_dim:
            raise ValueError(f"Expert and simulator raw AMP observations must both have width {self.raw_dim}")
        if expert.observation_dim != width:
            raise ValueError(f"Expert AMP features must have width {width}")
        window = (self.discriminator.num_frames, self.cfg.frame_stride)
        if (expert.num_frames, expert.frame_stride) != window or (policy.num_frames, policy.frame_stride) != window:
            raise ValueError(f"Expert and simulator AMP windows must both use (num_frames, frame_stride)={window}")
        if batch_size <= 0 or num_batches <= 0:
            raise ValueError("batch_size and num_batches must be positive")

        self.discriminator.train()
        if self._score is not self.discriminator:
            self._score.train()
        self.normalizer.train()
        expert_batches: list[torch.Tensor] = []
        policy_batches: list[torch.Tensor] = []
        for _ in range(num_batches):
            with torch.no_grad():
                expert_raw = expert.sample(batch_size).to(self.device)
                policy_raw = policy.sample(batch_size).to(self.device)
                expert_windows = self.amp_features(expert_raw)
                policy_windows = self.amp_features(policy_raw)
                self.normalizer.update(torch.cat((policy_windows.flatten(0, 1), expert_windows.flatten(0, 1)), dim=0))
                expert_batches.append(self.normalizer(expert_windows))
                policy_batches.append(self.normalizer(policy_windows))
        batches = TensorDict(
            {"expert": torch.stack(expert_batches), "policy": torch.stack(policy_batches)},
            batch_size=[num_batches],
        )
        if self._captured_shape != batches["expert"].shape:
            self._captured_shape = batches["expert"].shape
            self._captured_update = CapturedUpdate(self._update_from, self._graph_state)
        return self._captured_update(batches)

    def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
        """Run one optimizer step per minibatch and aggregate metrics."""
        totals: dict[str, list[torch.Tensor]] = {}
        for batch in batches.unbind(0):
            for name, value in self._train_batch(batch).items():
                totals.setdefault(name, []).append(value)
        return {f"AMP/{name}": torch.stack(values).mean() for name, values in totals.items()}

    def _train_batch(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """Optimize the discriminator on one normalized minibatch."""
        expert_windows = batch["expert"]
        policy_windows = batch["policy"]
        expert_logits = self._score(expert_windows)
        policy_logits = self._score(policy_windows)
        classification_loss = 0.5 * ((expert_logits - 1.0).square().mean() + (policy_logits + 1.0).square().mean())
        gradient_penalty = self._gradient_penalty(expert_windows)
        loss = classification_loss + gradient_penalty
        optimize_step(
            self.optimizers,
            loss,
            self._parameters,
            self.cfg.max_grad_norm,
        )
        return {
            "loss": loss.detach(),
            "classification_loss": classification_loss.detach(),
            "gradient_penalty": gradient_penalty.detach(),
            "expert_logit": expert_logits.detach().mean(),
            "policy_logit": policy_logits.detach().mean(),
        }

    def _gradient_penalty(self, expert_windows: torch.Tensor) -> torch.Tensor:
        """Apply the configured input-gradient penalty to expert windows."""
        inputs = expert_windows.detach().requires_grad_(True)
        gradients = torch.autograd.grad(self._score(inputs).sum(), inputs, create_graph=True)[0]
        return self.cfg.gradient_penalty * gradients.flatten(-2).square().sum(dim=-1).mean()

    def _reset_captured_update(self, _optimizer: torch.optim.Optimizer) -> None:
        """Warm up a new graph after restoring optimizer tensor storage."""
        self._captured_shape = None
        self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

    def _graph_state(self) -> list[torch.Tensor]:
        return graph_state((self.discriminator,), self.optimizers)

    @contextmanager
    def frozen(self) -> Iterator[None]:
        """Hold discriminator parameters and normalization fixed during an actor rollout."""
        parameters = tuple(self.discriminator.parameters())
        requires_grad = tuple(parameter.requires_grad for parameter in parameters)
        discriminator_training = self.discriminator.training
        normalizer_training = self.normalizer.training
        self.discriminator.eval().requires_grad_(False)
        self.normalizer.eval()
        try:
            yield
        finally:
            self.discriminator.train(discriminator_training)
            self.normalizer.train(normalizer_training)
            for parameter, trainable in zip(parameters, requires_grad, strict=True):
                parameter.requires_grad_(trainable)

    def reward(self, windows: torch.Tensor) -> torch.Tensor:
        """Score chronological AMP windows with input gradients enabled."""
        logits = self.discriminator(self.normalizer(windows)).squeeze(-1)
        return self.cfg.reward_coef * (1.0 - 0.25 * (logits - 1.0).square()).clamp_min(0.0)
