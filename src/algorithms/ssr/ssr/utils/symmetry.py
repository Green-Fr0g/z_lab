"""Left-right reflection of SSR observations and actions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch import nn

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _swap_left_right(names: Sequence[str]) -> torch.Tensor:
    """Return the indices of the opposite-side elements in the given order."""
    indices = {name: index for index, name in enumerate(names)}
    if len(indices) != len(names):
        raise ValueError("Mirror mappings require unique names.")
    partners = []
    for name in names:
        if name.startswith("left_"):
            partner = "right_" + name.removeprefix("left_")
        elif name.startswith("right_"):
            partner = "left_" + name.removeprefix("right_")
        else:
            partner = name
        if partner not in indices:
            raise ValueError(f"Missing mirror partner {partner!r} for {name!r}.")
        partners.append(indices[partner])
    return torch.tensor(partners, dtype=torch.long)


class SSRSymmetry(nn.Module):
    """Mirror raw policy and critic inputs before evaluating the networks.

    Observation transforms preserve the leading batch, time, and history axes.
    Recurrent replay can supply its independently tracked mirrored GRU state.
    """

    observation_groups = ("policy", "depth", "critic_task", "critic_foothold", "critic_style")

    def __init__(
        self,
        joint_names: Sequence[str],
        joint_signs: Mapping[str, int],
        style_body_names: Sequence[str],
        foot_names: Sequence[str],
        base_height_shape: tuple[int, int],
        feet_height_shape: tuple[int, int],
        observation_terms: Mapping[str, Sequence[str]],
    ) -> None:
        """Build feature maps in the environment's action and observation term order."""
        super().__init__()
        joint_indices = _swap_left_right(joint_names)
        joint_multipliers = torch.tensor([joint_signs[name] for name in joint_names])
        if not ((joint_multipliers.abs() == 1) & (joint_multipliers == joint_multipliers[joint_indices])).all():
            raise ValueError("Mirrored joints require matching signs of +1 or -1.")
        self.register_buffer("action_indices", joint_indices, persistent=False)
        self.register_buffer("action_signs", joint_multipliers.float(), persistent=False)

        linear_signs = torch.tensor([1, -1, 1])
        angular_signs = torch.tensor([-1, 1, -1])
        command_signs = torch.tensor([1, -1, -1])
        xyz = torch.arange(3)
        body_indices = _swap_left_right(style_body_names)
        body_position_indices = (body_indices[:, None] * 3 + xyz).flatten()
        body_orientation_indices = (body_indices[:, None] * 6 + torch.arange(6)).flatten()
        # The style critic stores the first two columns of R, flattened by row.
        # Reflection of the full rotation is S @ R @ S for S = diag(1, -1, 1).
        orientation_signs = (linear_signs[:, None] * linear_signs[None, :2]).flatten()
        base_heights = torch.arange(base_height_shape[0] * base_height_shape[1]).reshape(base_height_shape)
        foot_count = len(foot_names)
        feet_heights = torch.arange(foot_count * feet_height_shape[0] * feet_height_shape[1])
        feet_heights = feet_heights.reshape(foot_count, *feet_height_shape)[_swap_left_right(foot_names)]

        terms = {
            "base_lin_vel": (xyz, linear_signs),
            "base_ang_vel": (xyz, angular_signs),
            "projected_gravity": (xyz, linear_signs),
            "velocity_commands": (xyz, command_signs),
            "joint_pos_rel": (joint_indices, joint_multipliers),
            "joint_vel_rel": (joint_indices, joint_multipliers),
            "last_action": (joint_indices, joint_multipliers),
            "body_pos_b": (body_position_indices, linear_signs.repeat(len(style_body_names))),
            "body_ori_b": (body_orientation_indices, orientation_signs.repeat(len(style_body_names))),
            "base_height_map": (base_heights.flip(-1).flatten(), torch.ones(base_heights.numel(), dtype=torch.long)),
            "feet_height_map": (feet_heights.flip(-1).flatten(), torch.ones(feet_heights.numel(), dtype=torch.long)),
        }
        for group in self.observation_groups:
            if group == "depth":
                continue
            indices, signs = [], []
            offset = 0
            for term in observation_terms[group]:
                term_indices, term_signs = terms[term]
                indices.append(term_indices + offset)
                signs.append(term_signs)
                offset += term_indices.numel()
            self.register_buffer(f"{group}_indices", torch.cat(indices), persistent=False)
            self.register_buffer(f"{group}_signs", torch.cat(signs).float(), persistent=False)

    @classmethod
    def from_env(cls, env: ManagerBasedRLEnv) -> SSRSymmetry:
        """Build the mirror mapping from the task's observation layout and joint-axis signs."""
        cfg = env.cfg
        foothold = cfg.observations.critic_foothold
        return cls(
            cfg.actions.joint_position.joint_names,
            cfg.symmetry_joint_signs,
            cfg.observations.critic_style.body_pos_b.params["body_cfg"].body_names,
            foothold.feet_height_map.params["asset_cfg"].body_names,
            foothold.base_height_map.params["shape"],
            foothold.feet_height_map.params["shape"],
            env.observation_manager.active_terms,
        )

    def mirror_observations(self, obs: TensorDict) -> TensorDict:
        """Return the mirrored policy, depth and critic groups present in obs.

        Depth uses horizontal image reflection as an approximation for an
        off-center camera. Unrelated groups such as AMP and world-frame contact
        labels require their own transforms.
        """
        mirrored = {}
        for group in self.observation_groups:
            if group in obs:
                if group == "depth":
                    mirrored[group] = obs[group].flip(-1)
                else:
                    indices = getattr(self, f"{group}_indices")
                    signs = getattr(self, f"{group}_signs")
                    mirrored[group] = self._reflect(obs[group], indices, signs)
        return TensorDict(mirrored, batch_size=obs.batch_size, device=obs.device)

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Reflect actions or action means along the final axis."""
        return self._reflect(actions, self.action_indices, self.action_signs)

    def compute_mirror_loss(
        self,
        action_mean: torch.Tensor,
        mirrored_action_mean: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compare the mirrored-input mean with the detached reflection of the original mean.

        Both means must use corresponding batch or trajectory axes. For padded
        trajectories, the mask flags the valid time steps of those means.
        """
        if action_mean.shape != mirrored_action_mean.shape:
            raise ValueError("Expected original and mirrored action means with matching shapes.")
        target = self.mirror_actions(action_mean.detach())
        error = mirrored_action_mean - target
        if masks is None:
            return error.square().mean()
        if masks.shape != action_mean.shape[:-1] or masks.dtype != torch.bool:
            raise ValueError("Expected a boolean mask matching the leading action axes.")
        squared_error = error.masked_fill(~masks.unsqueeze(-1), 0.0).square()
        return squared_error.sum() / (masks.sum().clamp_min(1) * action_mean.shape[-1])

    @staticmethod
    def _reflect(values: torch.Tensor, indices: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
        """Select the opposite-side features and apply their reflection signs."""
        if values.shape[-1] != indices.numel():
            raise ValueError(f"Expected a feature width of {indices.numel()}, got {values.shape[-1]}.")
        return values.index_select(-1, indices.to(values.device)) * signs.to(device=values.device, dtype=values.dtype)
