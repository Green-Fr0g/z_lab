"""Variational context estimation for DreamWaQ."""

from __future__ import annotations

import copy
import torch
from pathlib import Path
from tempfile import TemporaryDirectory
from torch import nn
from torch.nn.functional import mse_loss

from rsl_rl.modules import MLP, EmpiricalNormalization
from rsl_rl.utils import resolve_nn_activation


class DreamWaQVAE(nn.Module):
    """Infer body velocity and latent context from a window of policy observations."""

    def __init__(
        self,
        history_shape: tuple[int, int],
        latent_dim: int,
        hidden_dims: list[int],
        activation: str = "elu",
        obs_normalization: bool = False,
        beta: float = 1.0,
    ) -> None:
        """Build a shared encoder and a mirrored decoder for the next observation."""
        super().__init__()
        history_length, policy_dim = history_shape
        if min(history_length, policy_dim, latent_dim) < 1 or not hidden_dims or min(hidden_dims) < 1:
            raise ValueError("DreamWaQ requires positive dimensions and at least one hidden layer.")

        self.history_shape = history_shape
        self.policy_dim = policy_dim
        self.latent_dim = latent_dim
        self.code_dim = 3 + latent_dim
        self.beta = beta
        self.obs_normalizer = EmpiricalNormalization(policy_dim) if obs_normalization else nn.Identity()

        layers = []
        input_dim = history_length * policy_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(input_dim, width), resolve_nn_activation(activation)])
            input_dim = width
        self.encoder = nn.Sequential(*layers)
        self.vel_mean = nn.Linear(input_dim, 3)
        self.vel_logvar = nn.Linear(input_dim, 3)
        self.latent_mean = nn.Linear(input_dim, latent_dim)
        self.latent_logvar = nn.Linear(input_dim, latent_dim)
        self.decoder = MLP(self.code_dim, policy_dim, hidden_dims[::-1], activation)

    @torch.no_grad()
    def update_normalization(self, policy: torch.Tensor) -> None:
        """Update shared frame statistics from raw rollout observations before padding."""
        if isinstance(self.obs_normalizer, EmpiricalNormalization):
            self.obs_normalizer.update(policy.reshape(-1, self.policy_dim))

    def encode(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate body velocity and the latent posterior from oldest to newest frame."""
        if history.shape[1:] != self.history_shape:
            raise ValueError(f"Expected history shape {self.history_shape}, got {history.shape[1:]}.")
        hidden = self.encoder(self.obs_normalizer(history).flatten(1))
        mean = torch.cat((self.vel_mean(hidden), self.latent_mean(hidden)), dim=-1)
        logvar = torch.cat((self.vel_logvar(hidden), self.latent_logvar(hidden)), dim=-1)
        return mean, logvar.clamp(-20.0, 10.0)

    @staticmethod
    def reparameterize(mean: torch.Tensor, logvar: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Sample velocity and latent coordinates using the supplied standard normal noise."""
        return mean + noise * torch.exp(0.5 * logvar)

    def forward(
        self,
        history: torch.Tensor,
        stochastic_output: bool = False,
        *,
        noise: torch.Tensor | None = None,
        return_posterior: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return [velocity, z], using posterior means unless sampling is requested.

        Supply rollout noise to replay a sample during PPO updates. Request the posterior
        mean and log variance alongside the context to reuse the same encoding for VAE supervision.
        """
        mean, logvar = self.encode(history)
        context = mean
        if stochastic_output:
            if noise is None:
                noise = torch.randn_like(mean)
            elif noise.shape != mean.shape:
                raise ValueError(f"Expected context noise shape {mean.shape}, got {noise.shape}.")
            context = self.reparameterize(mean, logvar, noise)
        if return_posterior:
            return context, mean, logvar
        return context

    def compute_losses(
        self,
        mean: torch.Tensor,
        logvar: torch.Tensor,
        target_velocity: torch.Tensor,
        next_policy: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Reuse the posterior for valid transitions and draw fresh noise for reconstruction."""
        sample = self.reparameterize(mean, logvar, torch.randn_like(mean))
        prediction = self.decoder(sample)
        velocity_mean, latent_mean = mean.split((3, self.latent_dim), dim=-1)
        velocity_logvar, latent_logvar = logvar.split((3, self.latent_dim), dim=-1)
        velocity_error = velocity_mean - target_velocity
        velocity_nll = 0.5 * (velocity_error.square() * (-velocity_logvar).exp() + velocity_logvar)
        kl = latent_mean.square() + latent_logvar.exp() - 1 - latent_logvar
        return {
            "velocity": velocity_nll.mean(),
            "reconstruction": mse_loss(prediction, self.obs_normalizer(next_policy)),
            "context_kl": self.beta * 0.5 * kl.sum(dim=-1).mean(),
        }

    def as_jit(self) -> nn.Module:
        """Return a deterministic encoder for TorchScript export."""
        return _TorchDreamWaQEncoder(self)

    def as_onnx(self, verbose: bool = False) -> _OnnxDreamWaQEncoder:
        """Return a deterministic encoder for ONNX export."""
        return _OnnxDreamWaQEncoder(self, verbose)

    def export_encoder(self, path: str | Path) -> None:
        """Export the posterior means for chronological policy history."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as staging:
            self.export_encoder_to_jit(staging)
            self.export_encoder_to_onnx(staging)
            for name in ("encoder.pt", "encoder.onnx"):
                (Path(staging) / name).replace(directory / name)

    def export_encoder_to_jit(self, path: str | Path) -> None:
        """Save the deterministic TorchScript encoder alongside the actor."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        torch.jit.script(self.as_jit().cpu().eval()).save(str(directory / "encoder.pt"))

    def export_encoder_to_onnx(self, path: str | Path, verbose: bool = False) -> None:
        """Save the deterministic ONNX encoder with dynamic batch size."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        model = self.as_onnx(verbose).cpu().eval()
        torch.onnx.export(
            model,
            model.get_dummy_inputs(),
            directory / "encoder.onnx",
            input_names=model.input_names,
            output_names=model.output_names,
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            opset_version=18,
            dynamo=True,
            external_data=False,
            verbose=verbose,
        )


class _TorchDreamWaQEncoder(nn.Module):
    """Export only the shared encoder and the two posterior mean heads."""

    def __init__(self, model: DreamWaQVAE) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.encoder = copy.deepcopy(model.encoder)
        self.vel_mean = copy.deepcopy(model.vel_mean)
        self.latent_mean = copy.deepcopy(model.latent_mean)

    def forward(self, policy_history: torch.Tensor) -> torch.Tensor:
        """Return [velocity_mean, latent_mean] for the actor."""
        history = self.obs_normalizer(policy_history)
        hidden = self.encoder(history.flatten(1))
        return torch.cat((self.vel_mean(hidden), self.latent_mean(hidden)), dim=-1)

    @torch.jit.export
    def reset(self) -> None:
        """Reset export state (no-op because the caller maintains history)."""
        pass


class _OnnxDreamWaQEncoder(_TorchDreamWaQEncoder):
    """Add ONNX input and output metadata to the deterministic encoder."""

    is_recurrent: bool = False

    def __init__(self, model: DreamWaQVAE, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.history_shape = model.history_shape

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        """Use two examples so the exporter can trace a dynamic batch dimension."""
        return (torch.zeros(2, *self.history_shape),)

    @property
    def input_names(self) -> list[str]:
        return ["policy_history"]

    @property
    def output_names(self) -> list[str]:
        return ["context"]
