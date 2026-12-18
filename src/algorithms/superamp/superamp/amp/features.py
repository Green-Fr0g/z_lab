"""AMP feature projection for expert, simulator, and model states."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from superamp.utils.math import small_matmul

if TYPE_CHECKING:
    from ..representations import StateRepresentation


@dataclass
class AMPFeatureCfg:
    """Select joints and links converted into AMP discriminator features."""

    joints_names: list[str] | None = None
    """Ordered policy joint names included as position/velocity features; None omits joints."""

    anchor_name: str | None = None
    """Tracked body defining the anchor frame for body features."""

    body_names: list[str] | None = None
    """Ordered tracked body names included as body features; None omits bodies."""


def feature_field(feature: Any, name: str, default: Any = None) -> Any:
    """Read one field from either a config dataclass/object or a dictionary."""
    if feature is None:
        return default
    if isinstance(feature, Mapping):
        return feature.get(name, default)
    return getattr(feature, name, default)


def resolve_feature_selection(
    feature: Any,
    joint_names: Sequence[str] | None = None,
    body_names: Sequence[str] | None = None,
) -> tuple[list[str] | None, str | None, list[str] | None]:
    """Validate a feature config and normalize its optional selection lists."""
    joints_names = feature_field(feature, "joints_names")
    anchor_name = feature_field(feature, "anchor_name")
    selected_bodies = feature_field(feature, "body_names")
    selected_joints = list(joints_names) if joints_names else None
    selected_body_names = list(selected_bodies) if selected_bodies else None
    if selected_joints is None and selected_body_names is None:
        raise ValueError("AMP feature requires joints_names or body_names")
    if selected_joints is not None and len(set(selected_joints)) != len(selected_joints):
        raise ValueError("AMP feature joint names must be unique")
    if selected_body_names is not None:
        if anchor_name is None:
            raise ValueError("AMP feature requires anchor_name when body_names is provided")
        if len(set(selected_body_names)) != len(selected_body_names):
            raise ValueError("AMP feature body names must be unique")
    if selected_joints is not None and joint_names is not None:
        missing = [name for name in selected_joints if name not in joint_names]
        if missing:
            raise ValueError(f"AMP feature joint names not found in robot joints: {missing}")
    if selected_body_names is not None and body_names is not None:
        missing = [name for name in selected_body_names if name not in body_names]
        if missing:
            raise ValueError(f"AMP feature body names not found in tracked links: {missing}")
        if anchor_name not in body_names:
            raise ValueError(f"AMP feature anchor name {anchor_name!r} not found in tracked links")
    return selected_joints, anchor_name, selected_body_names


class AMPFeatures:
    """Encode ordered joint/body AMP features from expert and model state."""

    def __init__(
        self,
        representation: StateRepresentation,
        feature: Any,
        joint_names: Sequence[str],
        body_names: Sequence[str],
    ) -> None:
        self.representation = representation
        self.joint_names = tuple(str(name) for name in joint_names)
        self.available_body_names = tuple(str(name) for name in body_names)
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("Representation joint names must be unique")
        if not self.available_body_names or len(set(self.available_body_names)) != len(self.available_body_names):
            raise ValueError("Representation body names must be nonempty and unique")
        if len(self.joint_names) != representation.num_joints:
            raise ValueError("Representation joint names must match the representation joint count")

        self.joints_names, self.anchor_name, self.body_names = resolve_feature_selection(
            feature, self.joint_names, self.available_body_names
        )
        device = representation.default_joint_pos.device
        self._num_joints = len(self.joint_names)
        self._joint_indices: torch.Tensor | None = None
        if self.joints_names is not None:
            joint_indices = [self.joint_names.index(name) for name in self.joints_names]
            self._joint_indices = torch.tensor(joint_indices, dtype=torch.long, device=device)
        self._anchor_index: int | None = None
        self._body_indices: torch.Tensor | None = None
        if self.body_names is not None:
            assert self.anchor_name is not None
            self._anchor_index = self.available_body_names.index(self.anchor_name)
            body_indices = [self.available_body_names.index(name) for name in self.body_names]
            self._body_indices = torch.tensor(body_indices, dtype=torch.long, device=device)
        joint_dim = 0 if self.joints_names is None else 2 * len(self.joints_names)
        body_dim = 0 if self.body_names is None else 15 * len(self.body_names)
        self.observation_dim = joint_dim + body_dim

    @property
    def anchor_index(self) -> int:
        """Anchor link index in the model's tracked-link order."""
        if self._anchor_index is None:
            raise RuntimeError("AMP feature configuration does not include body features")
        return self._anchor_index

    @property
    def body_indices(self) -> torch.Tensor:
        """Selected link indices in the model's tracked-link order."""
        if self._body_indices is None:
            raise RuntimeError("AMP feature configuration does not include body features")
        return self._body_indices

    def from_full_state(self, state: torch.Tensor) -> torch.Tensor:
        """Encode recorded states, including terminal simulator frames."""
        aux_state = self.representation.extract_aux_state(state)
        rep_state = self.representation.represent(state)
        joint_state = self.representation.joint_state(rep_state) if self._joint_indices is not None else None
        bodies = self.representation.world_frame_bodies(aux_state, rep_state)
        return self.from_bodies(*bodies, joint_state=joint_state)

    def from_bodies(
        self,
        positions: torch.Tensor,
        rotations: torch.Tensor,
        linear: torch.Tensor,
        angular: torch.Tensor,
        joint_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode decoded link poses, link-origin velocities, and optional joint state."""
        parts: list[torch.Tensor] = []
        if self._joint_indices is not None:
            if joint_state is None:
                raise ValueError("AMP joint features require joint_state")
            joint_pos, joint_vel = joint_state.split(self._num_joints, dim=-1)
            parts.append(joint_pos.index_select(-1, self._joint_indices))
            parts.append(joint_vel.index_select(-1, self._joint_indices))
        if self._body_indices is not None:
            assert self._anchor_index is not None
            ids = self._body_indices
            body_rot = rotations.index_select(-3, ids)
            body_lin = linear.index_select(-2, ids)
            body_ang = angular.index_select(-2, ids)
            parts.append(
                body_amp_features(
                    positions[..., self._anchor_index, :],
                    rotations[..., self._anchor_index, :, :],
                    positions.index_select(-2, ids),
                    body_rot,
                    body_lin,
                    body_ang,
                )
            )
        return torch.cat(parts, dim=-1)


def body_amp_features(
    anchor_pos_w: torch.Tensor,
    anchor_rot_w: torch.Tensor,
    body_pos_w: torch.Tensor,
    body_rot_w: torch.Tensor,
    body_lin_vel_w: torch.Tensor,
    body_ang_vel_w: torch.Tensor,
) -> torch.Tensor:
    """Encode ordered body poses in the anchor frame and twists in each body's frame.

    Rotations are world-frame rotation matrices. Linear velocities are measured
    at the link origins.
    """
    world_to_anchor = anchor_rot_w.transpose(-1, -2).unsqueeze(-3)
    relative_pos = small_matmul(world_to_anchor, (body_pos_w - anchor_pos_w.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    relative_rot = small_matmul(world_to_anchor, body_rot_w)[..., :2]
    world_to_body = body_rot_w.transpose(-1, -2)
    linear = small_matmul(world_to_body, body_lin_vel_w.unsqueeze(-1)).squeeze(-1)
    angular = small_matmul(world_to_body, body_ang_vel_w.unsqueeze(-1)).squeeze(-1)
    return torch.cat(
        (relative_pos.flatten(-2), relative_rot.flatten(-3), linear.flatten(-2), angular.flatten(-2)), dim=-1
    )
