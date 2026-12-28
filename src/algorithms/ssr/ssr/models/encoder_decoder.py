"""Recurrent cross-modal encoder and auxiliary decoders for SSR."""

from __future__ import annotations

import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from rsl_rl.modules import CNN, MLP, EmpiricalNormalization
from torch import nn
from torch.nn.functional import mse_loss


class ProprioceptionNormalizer(nn.Module):
    """Normalize every history frame with the same per-feature running statistics."""

    def __init__(self, proprioception_dim: int) -> None:
        """Initialize from the number of features in one proprioception frame."""
        super().__init__()
        if proprioception_dim < 1:
            raise ValueError("proprioception_dim must be positive.")
        self.proprioception_dim = proprioception_dim
        self.normalizer = EmpiricalNormalization(proprioception_dim)

    @torch.no_grad()
    def update_normalization(self, history: torch.Tensor) -> None:
        """Update from the newest frame of each valid history in the current rollout step."""
        if (
            history.ndim != 3
            or history.shape[0] < 1
            or history.shape[1] < 1
            or history.shape[2] != self.proprioception_dim
        ):
            raise ValueError(f"Expected a non-empty rollout batch shaped (B, H, {self.proprioception_dim}).")
        self.normalizer.update(history[:, -1, :])

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Normalize frames, then flatten the history and feature axes."""
        if history.ndim not in (3, 4) or history.shape[-2] < 1 or history.shape[-1] != self.proprioception_dim:
            raise ValueError(
                f"Expected proprioception history shaped (B, H, {self.proprioception_dim}) "
                f"or (T, B, H, {self.proprioception_dim})."
            )
        return self.normalizer(history).flatten(-2)


class SSREncoder(nn.Module):
    """Encode proprioceptive history and depth into three latent groups."""

    def __init__(self, history_dim: int, frame: int, latent_head_dim: int = 16) -> None:
        """Initialize from the flattened history width and its frame count."""
        super().__init__()
        if min(history_dim, frame, latent_head_dim) < 1:
            raise ValueError("history_dim, frame, and latent_head_dim must be positive.")
        if history_dim % frame != 0:
            raise ValueError("history_dim must be divisible by frame.")

        self.history_dim = history_dim
        self.frame = frame
        self.proprioception_dim = history_dim // frame
        self.latent_head_dim = latent_head_dim
        self.latent_dim = 3 * latent_head_dim
        self.obs_normalizer = ProprioceptionNormalizer(self.proprioception_dim)
        hidden_dims = (512, 256, 128)
        self.proprioception_encoder = MLP(self.history_dim, 128, hidden_dims)
        self.depth_encoder = CNN(
            input_dim=(36, 36),
            input_channels=1,
            output_channels=(32, 64, 128),
            kernel_size=(8, 4, 3),
            stride=(4, 2, 2),
        )
        self.temporal_encoder = nn.GRU(input_size=256, hidden_size=256)
        self.fusion_encoder = MLP(256, self.latent_dim, hidden_dims)

        self.feet_head = nn.Linear(self.latent_dim, latent_head_dim)
        self.base_head = nn.Linear(self.latent_dim, latent_head_dim)
        self.motion_mean = nn.Linear(self.latent_dim, latent_head_dim)
        self.motion_logvar = nn.Linear(self.latent_dim, latent_head_dim)

    def forward(
        self, history: torch.Tensor, depth: torch.Tensor, hidden_state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the actor latent, motion log variance, and next GRU state.

        The caller flattens each raw proprioceptive history to ``(B, H * D)``.
        Depth has shape ``(B, 1, 36, 36)``. Both inputs can include a leading
        time axis for sequence training. The caller carries the GRU state across
        steps and resets it at episode boundaries.
        """
        fused, next_hidden_state = self._encode_features(history, depth, hidden_state)
        latent = self._actor_latent(fused)
        logvar = self.motion_logvar(fused).clamp(-20.0, 10.0)
        return latent, logvar, next_hidden_state

    def normalize_history(self, history: torch.Tensor) -> torch.Tensor:
        """Apply shared frame statistics and return a flattened history."""
        return self.obs_normalizer(self._history_frames(history))

    @torch.no_grad()
    def update_normalization(self, history: torch.Tensor) -> None:
        """Update from the newest frame in each raw, flattened rollout history."""
        self.obs_normalizer.update_normalization(self._history_frames(history))

    def reparameterize(
        self, latent: torch.Tensor, motion_logvar: torch.Tensor, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Sample only the motion group and keep the two terrain groups unchanged.

        Use the same noise for rollout and PPO replay when training the actor on
        sampled latents. Reconstruction can draw its own independent sample.
        """
        if latent.shape[-1] != self.latent_dim:
            raise ValueError("Expected concatenated feet, base, and motion latent groups.")
        motion_mean = latent[..., -self.latent_head_dim :]
        if motion_logvar.shape != motion_mean.shape:
            raise ValueError("Expected motion log variance with the same shape as the motion mean.")
        if noise is None:
            noise = torch.randn_like(motion_mean)
        elif noise.shape != motion_mean.shape:
            raise ValueError("Expected noise with the same shape as the motion mean.")

        motion_sample = motion_mean + noise * torch.exp(0.5 * motion_logvar)
        return torch.cat((latent[..., : -self.latent_head_dim], motion_sample), dim=-1)

    def _history_frames(self, history: torch.Tensor) -> torch.Tensor:
        """Restore the frame and feature axes without changing the batch axes."""
        if history.ndim not in (2, 3) or history.shape[-1] != self.history_dim:
            raise ValueError(
                f"Expected flattened history shaped (B, {self.history_dim}) or (T, B, {self.history_dim})."
            )
        return history.unflatten(-1, (self.frame, self.proprioception_dim))

    def _encode_features(
        self, history: torch.Tensor, depth: torch.Tensor, hidden_state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the observation modalities and apply temporal fusion."""
        if depth.shape[-3:] != (1, 36, 36) or depth.shape[:-3] != history.shape[:-1]:
            raise ValueError("Expected depth with matching batch axes and trailing shape (1, 36, 36).")

        proprioception = self.proprioception_encoder(self.normalize_history(history))
        vision = self.depth_encoder(depth.flatten(0, -4)).reshape_as(proprioception)
        features = torch.cat((proprioception, vision), dim=-1)

        single_step = history.ndim == 2
        temporal, next_hidden_state = self.temporal_encoder(
            features.unsqueeze(0) if single_step else features, hidden_state
        )
        fused = self.fusion_encoder(temporal.squeeze(0) if single_step else temporal)
        return fused, next_hidden_state

    def _actor_latent(self, fused: torch.Tensor) -> torch.Tensor:
        """Concatenate the two terrain latents and the motion posterior mean."""
        return torch.cat((self.feet_head(fused), self.base_head(fused), self.motion_mean(fused)), dim=-1)

    def as_jit(self) -> _SSREncoderExport:
        """Return a deterministic, single-step encoder for TorchScript export."""
        return _SSREncoderExport(self)

    def as_onnx(self, verbose: bool = False) -> _SSREncoderExport:
        """Return a deterministic, single-step encoder for ONNX export."""
        return _SSREncoderExport(self, verbose)

    def export_encoder(self, path: str | Path) -> None:
        """Export the deterministic encoder to TorchScript and ONNX."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as staging:
            self.export_encoder_to_jit(staging)
            self.export_encoder_to_onnx(staging)
            for name in ("encoder.pt", "encoder.onnx"):
                (Path(staging) / name).replace(directory / name)

    def export_encoder_to_jit(self, path: str | Path) -> None:
        """Save the single-step TorchScript encoder as encoder.pt."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        model = torch.jit.script(self.as_jit().cpu().eval())
        torch.jit.freeze(model).save(str(directory / "encoder.pt"))

    def export_encoder_to_onnx(self, path: str | Path, verbose: bool = False) -> None:
        """Save the single-step ONNX encoder with dynamic batch size as encoder.onnx."""
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        model = self.as_onnx(verbose).cpu().eval()
        batch = torch.export.Dim("batch")
        torch.onnx.export(
            model,
            model.get_dummy_inputs(),
            directory / "encoder.onnx",
            input_names=model.input_names,
            output_names=model.output_names,
            dynamic_shapes=({0: batch}, {0: batch}, {1: batch}),
            opset_version=18,
            dynamo=True,
            external_data=False,
            verbose=model.verbose,
        )


class SSRDecoder(nn.Module):
    """Reconstruct height maps and predict next-step proprioception from SSR latents."""

    def __init__(
        self,
        proprioception_dim: int,
        feet_height_dim: int,
        base_height_dim: int,
        latent_head_dim: int = 16,
        hidden_dims: tuple[int, ...] | list[int] = (128,),
    ) -> None:
        """Initialize three independent MLP decoders for the task's target widths."""
        super().__init__()
        if min(proprioception_dim, feet_height_dim, base_height_dim, latent_head_dim) < 1 or not hidden_dims:
            raise ValueError("SSRDecoder requires positive dimensions and at least one hidden layer.")

        self.latent_head_dim = latent_head_dim
        self.feet_decoder = MLP(latent_head_dim, feet_height_dim, hidden_dims)
        self.base_decoder = MLP(latent_head_dim, base_height_dim, hidden_dims)
        self.motion_decoder = MLP(latent_head_dim, proprioception_dim, hidden_dims)

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict flattened feet and base heights and next proprioception from the supplied latent."""
        if latent.shape[-1] != 3 * self.latent_head_dim:
            raise ValueError("Expected concatenated feet, base, and motion latent groups.")
        feet, base, motion = latent.split(self.latent_head_dim, dim=-1)
        return self.feet_decoder(feet), self.base_decoder(base), self.motion_decoder(motion)


def compute_representation_losses(
    encoder: SSREncoder,
    decoder: SSRDecoder,
    latent: torch.Tensor,
    motion_logvar: torch.Tensor,
    feet_height: torch.Tensor,
    base_height: torch.Tensor,
    next_proprioception: torch.Tensor,
    noise: torch.Tensor | None = None,
    *,
    next_proprioception_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return unweighted reconstruction and posterior KL losses.

    Pass the mean latent returned by the encoder. Draw fresh reconstruction
    noise by default, independently of any noise recorded for PPO.
    The optional mask selects samples with a valid next proprioception frame.
    """
    sampled_latent = encoder.reparameterize(latent, motion_logvar, noise)
    feet, base, motion = decoder(sampled_latent)
    if feet.shape != feet_height.shape or base.shape != base_height.shape:
        raise ValueError("Expected terrain targets with the same shapes as the decoded height maps.")
    if motion.shape != next_proprioception.shape:
        raise ValueError("Expected next proprioception targets with the same shape as the prediction.")

    if next_proprioception_mask is None:
        motion_loss = mse_loss(motion, next_proprioception)
    else:
        if next_proprioception_mask.shape != motion.shape[:-1] or next_proprioception_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean next proprioception mask matching the leading axes.")
        motion_error = (motion - next_proprioception).masked_fill(~next_proprioception_mask.unsqueeze(-1), 0.0)
        motion_loss = motion_error.square().sum() / (next_proprioception_mask.sum().clamp_min(1) * motion.shape[-1])

    motion_mean = latent[..., -encoder.latent_head_dim :]
    kl = motion_mean.square() + motion_logvar.exp() - 1.0 - motion_logvar
    return {
        "feet_height": mse_loss(feet, feet_height),
        "base_height": mse_loss(base, base_height),
        "next_proprioception": motion_loss,
        "motion_kl": 0.5 * kl.sum(dim=-1).mean(),
    }


class _SSREncoderExport(nn.Module):
    """Export one deterministic control step with caller-managed GRU state."""

    is_recurrent = True

    def __init__(self, encoder: SSREncoder, verbose: bool = False) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(encoder)
        self.verbose = verbose

    def forward(
        self, history_flat: torch.Tensor, depth: torch.Tensor, h_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize a raw history and return the actor latent and next GRU state."""
        if history_flat.ndim != 2:
            raise ValueError("Encoder export expects single-step history shaped (B, history_dim).")
        fused, h_out = self.encoder._encode_features(history_flat, depth, h_in)
        return self.encoder._actor_latent(fused), h_out

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return single-step inputs with a sample batch size of two."""
        batch_size = 2
        gru = self.encoder.temporal_encoder
        return (
            torch.zeros(batch_size, self.encoder.history_dim),
            torch.zeros(batch_size, 1, 36, 36),
            torch.zeros(gru.num_layers, batch_size, gru.hidden_size),
        )

    @property
    def input_names(self) -> list[str]:
        """Return ONNX input names."""
        return ["history_flat", "depth", "h_in"]

    @property
    def output_names(self) -> list[str]:
        """Return ONNX output names."""
        return ["latent", "h_out"]
