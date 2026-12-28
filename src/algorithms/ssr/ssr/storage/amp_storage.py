"""Collect and sample terrain-routed AMP windows for SSR."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from rsl_rl.storage import AMPLoader
from tensordict import TensorDict


class AMPStorage:
    """Store raw policy windows and pair them with expert windows for the same discriminator."""

    def __init__(
        self,
        motion_files: Mapping[str, str | Path],
        feature: Any,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        terrain_column_names: Sequence[str],
        terrain_discriminator_ids: Mapping[str, int],
        capacity: int,
        device: str | torch.device = "cpu",
        num_frames: int = 5,
        frame_stride: int = 1,
        exclude_motion_names: Sequence[str] = (),
    ) -> None:
        """Load one expert directory per group, assigning discriminator IDs in mapping order.

        Pass the articulation's joint and body names and the terrain importer's
        column names. The feature config uses the AMP task's joints_names,
        body_names, and anchor_name fields.
        """
        if capacity < 1 or not motion_files:
            raise ValueError("Expected positive capacity and at least one expert motion group.")
        if not terrain_column_names:
            raise ValueError("Expected terrain column names from the terrain importer.")
        ids = [terrain_discriminator_ids[name] for name in terrain_column_names]
        if any(not 0 <= index < len(motion_files) for index in ids):
            raise ValueError("Terrain discriminator IDs must index the expert motion groups.")

        self.device = torch.device(device)
        self.capacity = capacity
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.discriminator_ids = {name: index for index, name in enumerate(motion_files)}
        self._terrain_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        self._expert_loaders = {
            name: AMPLoader(
                path,
                feature,
                joint_names,
                body_names,
                device=self.device,
                num_frames=num_frames,
                frame_stride=frame_stride,
                exclude_motion_names=tuple(exclude_motion_names),
            )
            for name, path in motion_files.items()
        }
        loader = next(iter(self._expert_loaders.values()))
        self.feature = loader.feature
        self.observation_dim = loader.observation_dim
        self.raw_dim = loader.raw_dim
        self._window_length = loader.window_length
        self._windows = torch.empty(capacity, num_frames, self.raw_dim, device=self.device)
        self._discriminator_ids = torch.empty(capacity, dtype=torch.long, device=self.device)
        self._history: torch.Tensor | None = None
        self._last_dones: torch.Tensor | None = None
        self._latest_discriminator_ids: torch.Tensor | None = None
        self._written = 0

    @property
    def size(self) -> int:
        """Return the number of windows available for policy sampling."""
        return min(self._written, self.capacity)

    @torch.no_grad()
    def insert(self, obs: TensorDict, dones: torch.Tensor) -> None:
        """Store raw windows ending at the current pre-action frames and their routing IDs.

        The done flags mark resets after the current action. On the next
        insertion, those environments start history with their new first frame.
        """
        raw = obs["amp"].to(self._windows)
        if raw.ndim != 2 or raw.shape[-1] != self.raw_dim or not len(raw):
            raise ValueError(f"Expected a nonempty AMP observation batch with width {self.raw_dim}.")
        if dones.shape not in ((len(raw),), (len(raw), 1)) or dones.dtype != torch.bool:
            raise ValueError("Expected one boolean done flag per environment.")
        columns = obs["amp_terrain"]
        if columns.shape != (len(raw), 1) or columns.is_floating_point() or columns.dtype == torch.bool:
            raise ValueError("Expected one integer terrain column per environment.")
        columns = columns[:, 0].to(device=self.device, dtype=torch.long)
        if ((columns < 0) | (columns >= len(self._terrain_ids))).any():
            raise ValueError("AMP terrain column is outside the terrain column map.")
        discriminator_ids = self._terrain_ids[columns]

        frame = raw.unsqueeze(1)
        if self._history is None:
            history = frame.repeat(1, self._window_length, 1)
        else:
            if len(raw) != len(self._history):
                raise ValueError("Environment count changed within the AMP rollout stream.")
            history = torch.cat((self._history[:, 1:], frame), dim=1)
            history = torch.where(self._last_dones[:, None, None], frame, history)

        windows = history[:, :: self.frame_stride]
        self._history = history
        self._last_dones = dones.reshape(-1).to(self.device, copy=True)
        self._latest_discriminator_ids = discriminator_ids

        # Write the latest windows and their IDs into the same ring slots.
        count = min(len(windows), self.capacity)
        indices = (torch.arange(count, device=self.device) + self._written) % self.capacity
        self._windows.index_copy_(0, indices, windows[-count:])
        self._discriminator_ids.index_copy_(0, indices, discriminator_ids[-count:])
        self._written += count

    @torch.no_grad()
    def get_latest_features(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the most recent policy windows as features and IDs in environment order."""
        if self._history is None or self._latest_discriminator_ids is None:
            raise RuntimeError("Insert an environment step before requesting its AMP features.")
        return self.feature(self._history[:, :: self.frame_stride]), self._latest_discriminator_ids

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample matched policy features, expert features, and discriminator IDs."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer.")

        indices = torch.randint(self.size, (batch_size,), device=self.device)
        policy_windows = self._windows[indices]
        discriminator_ids = self._discriminator_ids[indices]
        expert_windows = torch.empty_like(policy_windows)
        for name, index in self.discriminator_ids.items():
            rows = (discriminator_ids == index).nonzero(as_tuple=True)[0]
            if rows.numel() > 0:
                expert_windows[rows] = self._expert_loaders[name].sample(rows.numel())
        return self.feature(policy_windows), self.feature(expert_windows), discriminator_ids

    @torch.no_grad()
    def sample_expert(self, group_name: str, batch_size: int) -> torch.Tensor:
        """Sample expert feature windows directly from the named motion group."""
        return self.feature(self._expert_loaders[group_name].sample(batch_size))

    def feed_forward_generator(
        self, num_mini_batches: int, mini_batch_size: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield equal-size policy and expert mini-batches for each active discriminator.

        Feature tensors have shape (active_ids, mini_batch_size, num_frames,
        observation_dim). The IDs have shape (active_ids, mini_batch_size).
        Discriminators without policy windows are omitted until data is available.
        """
        if mini_batch_size < 1:
            raise ValueError("mini_batch_size must be positive.")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer.")

        stored_ids = self._discriminator_ids[: self.size]
        group_rows: dict[str, torch.Tensor] = {}
        for name, index in self.discriminator_ids.items():
            rows = (stored_ids == index).nonzero(as_tuple=True)[0]
            if rows.numel() > 0:
                group_rows[name] = rows

        group_ids = stored_ids.new_tensor([self.discriminator_ids[name] for name in group_rows])
        discriminator_ids = group_ids[:, None].expand(-1, mini_batch_size)
        for _ in range(num_mini_batches):
            policy_windows = []
            expert_windows = []
            for name, rows in group_rows.items():
                offsets = torch.randint(rows.numel(), (mini_batch_size,), device=self.device)
                policy_windows.append(self._windows[rows[offsets]])
                expert_windows.append(self._expert_loaders[name].sample(mini_batch_size))

            yield (
                self.feature(torch.stack(policy_windows)),
                self.feature(torch.stack(expert_windows)),
                discriminator_ids,
            )
