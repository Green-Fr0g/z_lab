"""Build future contact targets from SSR rollout observations."""

from __future__ import annotations

import torch

from isaaclab.utils.math import quat_apply_inverse


@torch.no_grad()
def foothold_labels(
    observations: torch.Tensor, next_observations: torch.Tensor, dones: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the next touchdown XY and a validity mask for each foot and action.

    Each label observation has shape ``(time, env, 15)`` and contains the
    world-frame base pose (XYZ, XYZW), both sole positions, and both contact
    flags. A true flag in ``dones`` of shape ``(time, env, 1)`` excludes the
    ending transition from contact detection and ends the search for earlier
    actions in that episode, including on time-outs.

    The targets have shape ``(time, env, 2, 2)`` in the pre-action base frame.
    The mask has shape ``(time, env, 2)``. Invalid targets are zero.
    """
    if observations.ndim != 3 or observations.shape[-1] != 15 or next_observations.shape != observations.shape:
        raise ValueError("Expected matching foothold label observations shaped (time, env, 15).")
    if dones.shape != (*observations.shape[:2], 1) or dones.dtype != torch.bool:
        raise ValueError("Expected boolean done flags shaped (time, env, 1).")

    contact = observations[..., 13:] > 0.5
    next_contact = next_observations[..., 13:] > 0.5
    touchdowns = ~contact & next_contact & ~dones
    feet_pos_w = next_observations[..., 7:13].unflatten(-1, (2, 3))

    valid = torch.empty_like(touchdowns)
    targets_w = torch.empty_like(feet_pos_w)
    future_valid = touchdowns.new_zeros(touchdowns.shape[1:])
    future_pos_w = feet_pos_w.new_zeros(feet_pos_w.shape[1:])
    for step in reversed(range(observations.shape[0])):
        future_valid = (future_valid & ~dones[step]) | touchdowns[step]
        future_pos_w = torch.where(touchdowns[step].unsqueeze(-1), feet_pos_w[step], future_pos_w)
        valid[step] = future_valid
        targets_w[step] = future_pos_w

    delta_w = targets_w - observations[..., None, :3]
    targets = quat_apply_inverse(observations[..., None, 3:7], delta_w)[..., :2]
    return targets.masked_fill(~valid.unsqueeze(-1), 0.0), valid
