"""Complete raw expert and policy AMP windows with configurable frame stride."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..amp import AMPFeatures


class ExpertTransitions:
    """Store complete raw expert clips and sample raw AMP windows."""

    def __init__(
        self,
        motion_path: str | Path,
        feature: Any,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        *,
        control_dt: float,
        num_frames: int = 2,
        frame_stride: int = 1,
        device: str | torch.device = "cpu",
        exclude_motion_names: Sequence[str] = (),
    ) -> None:
        if control_dt <= 0 or not math.isfinite(control_dt):
            raise ValueError("control_dt must be finite and positive")
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = _window_length(num_frames, frame_stride)
        self.feature = AMPFeatures(feature, joint_names, body_names)
        self.raw_dim = self.feature.raw_dim
        self.observation_dim = self.feature.observation_dim
        path = Path(motion_path)
        if not path.exists():
            raise FileNotFoundError(path)
        paths = [path] if path.is_file() else sorted(path.rglob("*.npz"))
        excluded = set(exclude_motion_names)
        self.motion_names: list[str] = []
        clips: list[torch.Tensor] = []
        for clip_path in paths:
            if clip_path.stem in excluded:
                continue
            clip = self._load_clip(clip_path, control_dt)
            if len(clip) >= self.window_length:
                clips.append(clip)
                self.motion_names.append(clip_path.stem)
        if not clips:
            raise ValueError(f"No expert clip with at least {self.window_length} frames found at {path}")

        lengths = torch.tensor([len(clip) for clip in clips], device=self.device)
        self._starts = lengths.cumsum(dim=0) - lengths
        self._start_counts = lengths - self.window_length + 1
        self._frame_offsets = torch.arange(num_frames, device=self.device) * frame_stride
        self._raw = torch.cat(clips)
        if self._raw.shape[-1] != self.raw_dim:
            raise ValueError("Expert raw AMP data do not match the configured raw width")

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample complete raw windows of shape (batch_size, num_frames, raw_dim)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        clips = torch.randint(len(self.motion_names), (batch_size,), device=self.device)
        offsets = (torch.rand(batch_size, device=self.device) * self._start_counts[clips]).long()
        indices = self._starts[clips] + offsets
        return self._raw[indices[:, None] + self._frame_offsets]

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[torch.Tensor]:
        """Yield complete raw expert window batches for optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)

    def _load_clip(self, path: Path, control_dt: float) -> torch.Tensor:
        with np.load(path, allow_pickle=False) as motion:
            required = (
                "dof_names",
                "dof_positions",
                "dof_velocities",
                "body_names",
                "body_positions",
                "body_rotations",
                "body_linear_velocities",
                "body_angular_velocities",
            )
            missing = [key for key in required if key not in motion]
            if missing:
                raise KeyError(f"{path} is missing AMP fields: {missing}")
            fps = float(motion["fps"].item())
            if not math.isclose(fps * control_dt, 1.0, rel_tol=1.0e-6):
                raise ValueError(f"{path}: expert FPS {fps:g} does not match control FPS {1 / control_dt:g}")
            dof_names = [str(name) for name in motion["dof_names"].tolist()]
            clip_body_names = [str(name) for name in motion["body_names"].tolist()]
            try:
                joint_ids = [dof_names.index(name) for name in self.feature.all_joint_names]
                body_ids = [clip_body_names.index(name) for name in self.feature.all_body_names]
            except ValueError as error:
                raise ValueError(f"{path}: missing required robot joint/body names: {error}") from error
            joint_ids_t = torch.tensor(joint_ids, dtype=torch.long, device=self.device)
            body_ids_t = torch.tensor(body_ids, dtype=torch.long, device=self.device)
            joint_pos = torch.as_tensor(motion["dof_positions"], dtype=torch.float32, device=self.device)
            joint_vel = torch.as_tensor(motion["dof_velocities"], dtype=torch.float32, device=self.device)
            positions = torch.as_tensor(motion["body_positions"], dtype=torch.float32, device=self.device)
            rotations = torch.as_tensor(motion["body_rotations"], dtype=torch.float32, device=self.device)
            linear = torch.as_tensor(motion["body_linear_velocities"], dtype=torch.float32, device=self.device)
            angular = torch.as_tensor(motion["body_angular_velocities"], dtype=torch.float32, device=self.device)
        return torch.cat(
            (
                joint_pos.index_select(1, joint_ids_t).flatten(1),
                joint_vel.index_select(1, joint_ids_t).flatten(1),
                positions.index_select(1, body_ids_t).flatten(1, 2),
                rotations.index_select(1, body_ids_t).flatten(1, 2),
                linear.index_select(1, body_ids_t).flatten(1, 2),
                angular.index_select(1, body_ids_t).flatten(1, 2),
            ),
            dim=-1,
        )


class AMPReplayBuffer:
    """Store complete raw imagined policy windows in a fixed-capacity ring."""

    def __init__(
        self,
        observation_dim: int,
        capacity: int,
        device: str | torch.device = "cpu",
        *,
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        if observation_dim <= 0 or capacity <= 0:
            raise ValueError("observation_dim and capacity must be positive")
        self.observation_dim = observation_dim
        self.capacity = capacity
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = _window_length(num_frames, frame_stride)
        self.size = 0
        self._position = 0
        self._windows = torch.empty(capacity, num_frames, observation_dim, device=self.device)

    @property
    def raw_dim(self) -> int:
        return self.observation_dim

    @torch.no_grad()
    def insert_windows(self, windows: torch.Tensor) -> None:
        """Store raw windows of shape (batch_size, window_length, raw_dim)."""
        expected_shape = (self.window_length, self.observation_dim)
        if windows.ndim != 3 or windows.shape[1:] != expected_shape:
            raise ValueError(f"AMP windows must have shape (batch_size, {expected_shape[0]}, {expected_shape[1]})")
        windows = windows[-self.capacity :, :: self.frame_stride]
        count = len(windows)
        if count == 0:
            return
        first_count = min(count, self.capacity - self._position)
        end = self._position + first_count
        self._windows[self._position : end].copy_(windows[:first_count])
        self._windows[: count - first_count].copy_(windows[first_count:])
        self._position = (self._position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample raw stored windows of shape (batch_size, num_frames, raw_dim)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return self._windows[indices]

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[torch.Tensor]:
        """Yield raw replay window batches for the requested number of optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)


def _window_length(num_frames: int, frame_stride: int) -> int:
    if num_frames < 2 or frame_stride < 1:
        raise ValueError("AMP windows require num_frames >= 2 and frame_stride >= 1")
    return 1 + (num_frames - 1) * frame_stride
