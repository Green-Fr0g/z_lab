# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Store complete raw AMP data and convert sampled windows into AMP features."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, subtract_frame_transforms


def _window_length(num_frames: int, frame_stride: int) -> int:
    """Return the number of consecutive raw frames needed for a strided window."""
    if num_frames < 2 or frame_stride < 1:
        raise ValueError("AMP windows require num_frames >= 2 and frame_stride >= 1")
    return 1 + (num_frames - 1) * frame_stride


def _feature_field(feature: Any, name: str, default: Any = None) -> Any:
    """Read one field from either a configclass instance or a config dictionary."""
    if feature is None:
        return default
    if isinstance(feature, dict):
        return feature.get(name, default)
    return getattr(feature, name, default)


class AMPFeature:
    """Convert complete raw robot data into a configurable AMP feature vector.

    Raw layout (complete, unchanged between task and expert NPZ):
    ``joint_pos(all) + joint_vel(all) + body_pos(all, 3) + body_quat(all, 4)
    + body_lin(all, 3) + body_ang(all, 3)``.

    Feature blocks are selected by the feature config:
    - ``joints_names`` present: append joint positions and velocities for those joints.
    - ``body_names`` present: append anchor-relative positions, relative orientation
      first two columns, and body-frame linear/angular velocities for those bodies.
    """

    def __init__(self, feature: Any, joint_names: Sequence[str], body_names: Sequence[str]) -> None:
        self.all_joint_names = tuple(str(name) for name in joint_names)
        self.all_body_names = tuple(str(name) for name in body_names)
        if not self.all_joint_names or len(set(self.all_joint_names)) != len(self.all_joint_names):
            raise ValueError("AMPFeature requires unique nonempty joint names")
        if not self.all_body_names or len(set(self.all_body_names)) != len(self.all_body_names):
            raise ValueError("AMPFeature requires unique nonempty body names")

        joints_names = _feature_field(feature, "joints_names")
        selected_bodies = _feature_field(feature, "body_names")
        anchor_name = _feature_field(feature, "anchor_name")
        self.joints_names = list(joints_names) if joints_names else None
        self.body_names = list(selected_bodies) if selected_bodies else None
        self.anchor_name = anchor_name

        if self.joints_names is None and self.body_names is None:
            raise ValueError("AMP feature requires joints_names or body_names")

        self._joint_ids: list[int] | None = None
        if self.joints_names is not None:
            try:
                self._joint_ids = [self.all_joint_names.index(name) for name in self.joints_names]
            except ValueError as exc:
                raise ValueError(f"AMP feature joint name not found: {exc}") from exc

        self._anchor_id: int | None = None
        self._body_ids: list[int] | None = None
        if self.body_names is not None:
            if self.anchor_name is None:
                raise ValueError("AMP feature requires anchor_name when body_names is provided")
            try:
                self._anchor_id = self.all_body_names.index(self.anchor_name)
                self._body_ids = [self.all_body_names.index(name) for name in self.body_names]
            except ValueError as exc:
                raise ValueError(f"AMP feature body name not found: {exc}") from exc

        joint_dim = 0 if self.joints_names is None else 2 * len(self.joints_names)
        body_dim = 0 if self.body_names is None else 15 * len(self.body_names)
        self.observation_dim = joint_dim + body_dim
        self.raw_dim = 2 * len(self.all_joint_names) + 13 * len(self.all_body_names)

    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.shape[-1] != self.raw_dim:
            raise ValueError(f"Expected complete raw AMP data with width {self.raw_dim}, got {raw.shape[-1]}")
        leading_shape = raw.shape[:-1]
        flat = raw.reshape(-1, self.raw_dim)
        jn = len(self.all_joint_names)
        bn = len(self.all_body_names)
        offsets = (0, jn, 2 * jn)
        offset = offsets[-1]
        joint_pos = flat[:, offsets[0] : offsets[1]]
        joint_vel = flat[:, offsets[1] : offsets[2]]
        body_pos = flat[:, offset : offset + 3 * bn].reshape(-1, bn, 3)
        offset += 3 * bn
        body_quat = flat[:, offset : offset + 4 * bn].reshape(-1, bn, 4)
        offset += 4 * bn
        body_lin = flat[:, offset : offset + 3 * bn].reshape(-1, bn, 3)
        offset += 3 * bn
        body_ang = flat[:, offset : offset + 3 * bn].reshape(-1, bn, 3)
        offset += 3 * bn
        if offset != self.raw_dim:
            raise ValueError("Raw AMP data width does not match its complete-data layout")

        parts: list[torch.Tensor] = []
        if self._joint_ids is not None:
            joint_ids = torch.tensor(self._joint_ids, dtype=torch.long, device=flat.device)
            parts.append(joint_pos.index_select(1, joint_ids))
            parts.append(joint_vel.index_select(1, joint_ids))
        if self._body_ids is not None and self._anchor_id is not None:
            body_ids = torch.tensor(self._body_ids, dtype=torch.long, device=flat.device)
            anchor_pos = body_pos[:, self._anchor_id : self._anchor_id + 1]
            anchor_quat = body_quat[:, self._anchor_id : self._anchor_id + 1]
            body_pos_sel = body_pos.index_select(1, body_ids)
            body_quat_sel = body_quat.index_select(1, body_ids)
            body_lin_sel = body_lin.index_select(1, body_ids)
            body_ang_sel = body_ang.index_select(1, body_ids)
            relative_pos, relative_rot = subtract_frame_transforms(
                anchor_pos.expand_as(body_pos_sel),
                anchor_quat.expand_as(body_quat_sel),
                body_pos_sel,
                body_quat_sel,
            )
            relative_ori = matrix_from_quat(relative_rot)[..., :, :2].flatten(start_dim=1)
            body_linear = quat_apply_inverse(
                body_quat_sel.reshape(-1, 4), body_lin_sel.reshape(-1, 3)
            ).reshape(body_pos_sel.shape)
            body_angular = quat_apply_inverse(
                body_quat_sel.reshape(-1, 4), body_ang_sel.reshape(-1, 3)
            ).reshape(body_pos_sel.shape)
            parts.extend(
                (
                    relative_pos.flatten(start_dim=1),
                    relative_ori,
                    body_linear.flatten(start_dim=1),
                    body_angular.flatten(start_dim=1),
                )
            )
        features = torch.cat(parts, dim=-1)
        return features.reshape(*leading_shape, self.observation_dim)


class AMPLoader:
    """Store complete raw expert clips and sample strided raw windows.

    Expert windows are always taken strictly from real consecutive frames inside
    a clip; clips shorter than the window length are skipped and no frames are
    repeated or padded. Feature conversion happens when windows are retrieved.
    """

    def __init__(
        self,
        motion_file: str | Path,
        feature: Any,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        device: str | torch.device = "cpu",
        exclude_motion_names: tuple[str, ...] | list[str] = (),
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = _window_length(num_frames, frame_stride)
        self.feature = AMPFeature(feature, joint_names, body_names)
        self.raw_dim = self.feature.raw_dim
        self.observation_dim = self.feature.observation_dim

        path = Path(motion_file)
        if not path.exists():
            raise FileNotFoundError(f"AMP motion path does not exist: {path}")
        files = [path] if path.is_file() else sorted(path.rglob("*.npz"))
        excluded = set(exclude_motion_names)
        files = [file for file in files if file.stem not in excluded]
        if not files:
            raise ValueError(f"No AMP motion NPZ files found under {path}")

        clips: list[torch.Tensor] = []
        self.motion_names: list[str] = []
        for file in files:
            with np.load(file, allow_pickle=False) as data:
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
                missing = [key for key in required if key not in data]
                if missing:
                    raise KeyError(f"{file} is missing AMP fields: {missing}")
                dof_names = [str(name) for name in data["dof_names"].tolist()]
                clip_body_names = [str(name) for name in data["body_names"].tolist()]
                try:
                    joint_ids = [dof_names.index(name) for name in self.feature.all_joint_names]
                    body_ids = [clip_body_names.index(name) for name in self.feature.all_body_names]
                except ValueError as exc:
                    raise ValueError(f"{file} is missing required robot joint/body names: {exc}") from exc
                joint_pos = torch.as_tensor(data["dof_positions"], dtype=torch.float32, device=self.device)
                joint_vel = torch.as_tensor(data["dof_velocities"], dtype=torch.float32, device=self.device)
                positions = torch.as_tensor(data["body_positions"], dtype=torch.float32, device=self.device)
                rotations = torch.as_tensor(data["body_rotations"], dtype=torch.float32, device=self.device)
                linear = torch.as_tensor(data["body_linear_velocities"], dtype=torch.float32, device=self.device)
                angular = torch.as_tensor(data["body_angular_velocities"], dtype=torch.float32, device=self.device)
            raw = torch.cat(
                (
                    joint_pos.index_select(1, torch.tensor(joint_ids, device=self.device)).flatten(start_dim=1),
                    joint_vel.index_select(1, torch.tensor(joint_ids, device=self.device)).flatten(start_dim=1),
                    positions.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                    rotations.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                    linear.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                    angular.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                ),
                dim=-1,
            )
            if raw.shape[0] < self.window_length:
                continue
            clips.append(raw.contiguous())
            self.motion_names.append(file.stem)

        if not clips:
            raise ValueError(
                f"AMP motion files under {path} do not contain a clip with at least {self.window_length} frames"
            )
        if any(clip.shape[-1] != self.raw_dim for clip in clips):
            raise ValueError("AMP motion files have inconsistent raw observation dimensions")

        lengths = torch.tensor([len(clip) for clip in clips], device=self.device)
        self._starts = lengths.cumsum(dim=0) - lengths
        self._start_counts = lengths - self.window_length + 1
        self._frame_offsets = torch.arange(num_frames, device=self.device) * frame_stride
        self._raw = torch.cat(clips, dim=0)

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample complete raw expert windows of shape (batch_size, num_frames, raw_dim)."""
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


class ReplayBuffer:
    """Store complete raw policy AMP windows, padding episode history with its first frame."""

    def __init__(
        self,
        observation_dim: int,
        capacity: int,
        device: str | torch.device = "cpu",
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
        self._history: torch.Tensor | None = None
        self._reset_next: torch.Tensor | None = None
        self._written = 0
        self._windows = torch.empty(
            capacity, num_frames, observation_dim, device=self.device, dtype=torch.float32
        )

    @property
    def size(self) -> int:
        return min(self._written, self.capacity)

    @torch.no_grad()
    def insert(self, observations: torch.Tensor, done: torch.Tensor) -> None:
        """Collect complete raw pre-action observations [env, raw_dim]; done marks the reset after this action."""
        if observations.ndim != 2 or observations.shape[1] != self.observation_dim:
            raise ValueError("Expected one complete raw AMP observation vector per environment.")
        if done.dtype != torch.bool or done.shape != observations.shape[:1]:
            raise ValueError("Expected one boolean post-step reset flag per environment.")
        frame = observations.to(self._windows).unsqueeze(1)
        if self._history is None:
            self._history = frame.repeat(1, self.window_length, 1)
        else:
            if len(self._history) != len(frame):
                raise ValueError("Environment count changed within an AMP collection stream.")
            self._history = torch.cat((self._history[:, 1:], frame), dim=1)
            torch.where(self._reset_next[:, None, None], frame, self._history, out=self._history)
        self._reset_next = done.to(device=self.device, copy=True)

        windows = self._history[-self.capacity :, :: self.frame_stride]
        position = self._written % self.capacity
        first_count = min(len(windows), self.capacity - position)
        self._windows[position : position + first_count].copy_(windows[:first_count])
        self._windows[: len(windows) - first_count].copy_(windows[first_count:])
        self._written += len(windows)

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample complete raw stored windows of shape (batch_size, num_frames, raw_dim)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return self._windows[indices]

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[torch.Tensor]:
        """Yield complete raw replay window batches for the requested number of optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)
