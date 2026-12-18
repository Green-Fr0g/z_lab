"""Complete raw AMP observations, feature projection, and model-state encoding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from superamp.utils.math import quat_to_matrix, small_matmul

if TYPE_CHECKING:
    from ..kinematics import ForwardKinematics
    from ..representations import StateRepresentation


@dataclass
class AMPFeatureCfg:
    """Select joints and links converted into AMP discriminator features."""

    joints_names: list[str] | None = None
    """Ordered robot joint names included as position/velocity features; None omits joints."""

    anchor_name: str | None = None
    """Robot body defining the anchor frame for body features."""

    body_names: list[str] | None = None
    """Ordered robot body names included as body features; None omits bodies."""


def feature_field(feature: Any, name: str, default: Any = None) -> Any:
    """Read one field from either a config dataclass/object or a dictionary."""
    if feature is None:
        return default
    if isinstance(feature, Mapping):
        return feature.get(name, default)
    return getattr(feature, name, default)


class AMPFeatures:
    """Convert complete raw robot data into configurable AMP feature vectors.

    Raw layout matches the AMP task observation and expert NPZ convention:
    ``joint_pos(all) + joint_vel(all) + body_pos(all, 3) + body_quat(all, 4)
    + body_lin(all, 3) + body_ang(all, 3)``.
    """

    def __init__(self, feature: Any, joint_names: Sequence[str], body_names: Sequence[str]) -> None:
        self.all_joint_names = tuple(str(name) for name in joint_names)
        self.all_body_names = tuple(str(name) for name in body_names)
        if not self.all_joint_names or len(set(self.all_joint_names)) != len(self.all_joint_names):
            raise ValueError("AMPFeatures requires unique nonempty joint names")
        if not self.all_body_names or len(set(self.all_body_names)) != len(self.all_body_names):
            raise ValueError("AMPFeatures requires unique nonempty body names")

        joints_names = feature_field(feature, "joints_names")
        selected_bodies = feature_field(feature, "body_names")
        anchor_name = feature_field(feature, "anchor_name")
        self.joints_names = list(joints_names) if joints_names else None
        self.body_names = list(selected_bodies) if selected_bodies else None
        self.anchor_name = anchor_name
        if self.joints_names is None and self.body_names is None:
            raise ValueError("AMP feature requires joints_names or body_names")
        if self.joints_names is not None and len(set(self.joints_names)) != len(self.joints_names):
            raise ValueError("AMP feature joint names must be unique")
        if self.body_names is not None:
            if self.anchor_name is None:
                raise ValueError("AMP feature requires anchor_name when body_names is provided")
            if len(set(self.body_names)) != len(self.body_names):
                raise ValueError("AMP feature body names must be unique")

        self._joint_ids: list[int] | None = None
        self._joint_ids_tensor: torch.Tensor | None = None
        if self.joints_names is not None:
            try:
                self._joint_ids = [self.all_joint_names.index(name) for name in self.joints_names]
            except ValueError as exc:
                raise ValueError(f"AMP feature joint name not found: {exc}") from exc
        self._anchor_id: int | None = None
        self._body_ids: list[int] | None = None
        self._body_ids_tensor: torch.Tensor | None = None
        if self.body_names is not None:
            try:
                assert self.anchor_name is not None
                self._anchor_id = self.all_body_names.index(self.anchor_name)
                self._body_ids = [self.all_body_names.index(name) for name in self.body_names]
            except ValueError as exc:
                raise ValueError(f"AMP feature body name not found: {exc}") from exc

        joint_dim = 0 if self.joints_names is None else 2 * len(self.joints_names)
        body_dim = 0 if self.body_names is None else 15 * len(self.body_names)
        self.observation_dim = joint_dim + body_dim
        self.raw_dim = 2 * len(self.all_joint_names) + 13 * len(self.all_body_names)

    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        """Convert complete raw data with trailing dimension ``raw_dim`` to AMP features."""
        if raw.shape[-1] != self.raw_dim:
            raise ValueError(f"Expected complete raw AMP data with width {self.raw_dim}, got {raw.shape[-1]}")
        leading_shape = raw.shape[:-1]
        flat = raw.reshape(-1, self.raw_dim)
        num_joints = len(self.all_joint_names)
        num_bodies = len(self.all_body_names)
        joint_pos = flat[:, :num_joints]
        joint_vel = flat[:, num_joints : 2 * num_joints]
        offset = 2 * num_joints
        body_pos = flat[:, offset : offset + 3 * num_bodies].reshape(-1, num_bodies, 3)
        offset += 3 * num_bodies
        body_quat = flat[:, offset : offset + 4 * num_bodies].reshape(-1, num_bodies, 4)
        offset += 4 * num_bodies
        body_lin = flat[:, offset : offset + 3 * num_bodies].reshape(-1, num_bodies, 3)
        offset += 3 * num_bodies
        body_ang = flat[:, offset : offset + 3 * num_bodies].reshape(-1, num_bodies, 3)
        offset += 3 * num_bodies
        if offset != self.raw_dim:
            raise ValueError("Raw AMP data width does not match its complete-data layout")

        parts: list[torch.Tensor] = []
        if self._joint_ids is not None:
            if self._joint_ids_tensor is None or self._joint_ids_tensor.device != flat.device:
                self._joint_ids_tensor = torch.tensor(self._joint_ids, dtype=torch.long, device=flat.device)
            joint_ids = self._joint_ids_tensor
            parts.append(joint_pos.index_select(1, joint_ids))
            parts.append(joint_vel.index_select(1, joint_ids))
        if self._body_ids is not None and self._anchor_id is not None:
            if self._body_ids_tensor is None or self._body_ids_tensor.device != flat.device:
                self._body_ids_tensor = torch.tensor(self._body_ids, dtype=torch.long, device=flat.device)
            body_ids = self._body_ids_tensor
            body_pos_sel = body_pos.index_select(1, body_ids)
            body_quat_sel = body_quat.index_select(1, body_ids)
            body_lin_sel = body_lin.index_select(1, body_ids)
            body_ang_sel = body_ang.index_select(1, body_ids)
            parts.append(
                body_amp_features(
                    body_pos[:, self._anchor_id],
                    quat_to_matrix(body_quat[:, self._anchor_id]),
                    body_pos_sel,
                    quat_to_matrix(body_quat_sel),
                    body_lin_sel,
                    body_ang_sel,
                )
            )
        features = torch.cat(parts, dim=-1)
        return features.reshape(*leading_shape, self.observation_dim)


class AMPStateEncoder:
    """Construct complete raw AMP observations from world-model representation state."""

    def __init__(
        self,
        representation: StateRepresentation,
        forward_kinematics: ForwardKinematics,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        model_joint_names: Sequence[str],
        model_body_names: Sequence[str],
    ) -> None:
        self.representation = representation
        self.forward_kinematics = forward_kinematics
        self.joint_names = tuple(str(name) for name in joint_names)
        self.body_names = tuple(str(name) for name in body_names)
        self.model_joint_names = tuple(str(name) for name in model_joint_names)
        self.model_body_names = tuple(str(name) for name in model_body_names)
        if len(self.model_joint_names) != representation.num_joints:
            raise ValueError("Full kinematics joint names must match representation joints")
        missing_joints = [name for name in self.joint_names if name not in self.model_joint_names]
        if missing_joints:
            raise ValueError(f"Raw AMP joints missing from policy joint order: {missing_joints}")
        missing_bodies = [name for name in self.body_names if name not in self.model_body_names]
        if missing_bodies:
            raise ValueError(f"Raw AMP bodies missing from full kinematics model: {missing_bodies}")
        device = representation.default_joint_pos.device
        self._joint_order = torch.tensor(
            [self.model_joint_names.index(name) for name in self.joint_names], dtype=torch.long, device=device
        )
        self._body_order = torch.tensor(
            [self.model_body_names.index(name) for name in self.body_names], dtype=torch.long, device=device
        )
        self.raw_dim = 2 * len(self.joint_names) + 13 * len(self.body_names)

    def from_full_state(self, state: torch.Tensor) -> torch.Tensor:
        """Build raw AMP observations for recorded states, including history/window states."""
        aux_state = self.representation.extract_aux_state(state)
        rep_state = self.representation.represent(state)
        joint_state = self.representation.joint_state(rep_state)
        bodies = self.representation.world_frame_bodies(aux_state, rep_state)
        return self.from_bodies(aux_state, joint_state, bodies)

    def from_bodies(
        self,
        aux_state: torch.Tensor,
        joint_state: torch.Tensor,
        bodies: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Build raw AMP observations from decoded root, joint, and tracked-body state."""
        _, _, linear, angular = bodies
        joint_pos, joint_vel = joint_state.split(self.representation.num_joints, dim=-1)
        root_pos = aux_state[..., :3]
        root_quat = aux_state[..., 3:7]
        root_lin_vel = linear[..., 0, :]
        root_ang_vel = angular[..., 0, :]
        positions, quaternions, linear_velocities, angular_velocities = self.forward_kinematics(
            root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel
        )
        positions = positions.index_select(-2, self._body_order)
        quaternions = quaternions.index_select(-2, self._body_order)
        linear_velocities = linear_velocities.index_select(-2, self._body_order)
        angular_velocities = angular_velocities.index_select(-2, self._body_order)
        joint_pos = joint_pos.index_select(-1, self._joint_order)
        joint_vel = joint_vel.index_select(-1, self._joint_order)
        return torch.cat(
            (
                joint_pos,
                joint_vel,
                positions.flatten(-2),
                quaternions.flatten(-2),
                linear_velocities.flatten(-2),
                angular_velocities.flatten(-2),
            ),
            dim=-1,
        )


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
