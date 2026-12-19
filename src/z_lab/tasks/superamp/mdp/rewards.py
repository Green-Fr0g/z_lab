"""Velocity tracking and control-step regularization terms for SuperAMP."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ControlStepJointAccL2(ManagerTermBase):
    """Penalize control-step joint acceleration matching the learned world-model rollout.

    Isaac Lab's articulation ``joint_acc`` uses the final physics-substep finite
    difference. The world model only observes control-rate states, so its
    acceleration term is ``(qdot[t+1] - qdot[t]) / step_dt``; this reward keeps
    the task definition identical to that rollout reward.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._previous_vel: torch.Tensor | None = None
        self._has_previous = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._has_previous[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        velocity = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
        if self._previous_vel is None:
            self._previous_vel = torch.zeros_like(velocity)
        has_previous = self._has_previous.clone()
        acceleration = (velocity - self._previous_vel) / env.step_dt
        self._previous_vel.copy_(velocity)
        self._has_previous.fill_(True)
        cost = acceleration.square().sum(dim=-1)
        return torch.where(has_previous, cost, torch.zeros_like(cost))
