"""Flat locomotion commands with curriculum limits and dedicated motion modes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class UniformLevelVelocityCommand(UniformVelocityCommand):
    """Sample standing, lateral, turning and mixed commands from the current ranges."""

    cfg: UniformLevelVelocityCommandCfg

    def __init__(self, cfg: UniformLevelVelocityCommandCfg, env: ManagerBasedEnv):
        probabilities = (cfg.rel_standing_envs, cfg.rel_lateral_envs, cfg.rel_turning_envs)
        if any(not 0.0 <= p <= 1.0 for p in probabilities) or sum(probabilities) > 1.0:
            raise ValueError("Motion probabilities must be in [0, 1] and sum to at most 1.")
        super().__init__(cfg, env)

    def _resample_command(self, env_ids: Sequence[int] | torch.Tensor | slice) -> None:
        count = len(range(self.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        ranges = self.cfg.ranges

        # 一次采样决定指令类型，四种模式互斥。
        draw = torch.rand(count, device=self.device)
        standing_end = self.cfg.rel_standing_envs
        lateral_end = standing_end + self.cfg.rel_lateral_envs
        turning_end = lateral_end + self.cfg.rel_turning_envs
        standing = draw < standing_end
        lateral = (draw >= standing_end) & (draw < lateral_end)
        turning = (draw >= lateral_end) & (draw < turning_end)
        mixed = draw >= turning_end
        self.is_standing_env[env_ids] = standing

        # 侧移只保留 y 轴线速度，原地旋转只保留 z 轴角速度。
        velocity = torch.empty((count, 3), device=self.device)
        velocity[:, 0].uniform_(*ranges.lin_vel_x).masked_fill_(~mixed, 0.0)
        velocity[:, 1].uniform_(*ranges.lin_vel_y).masked_fill_(standing | turning, 0.0)
        velocity[:, 2].uniform_(*ranges.ang_vel_z).masked_fill_(standing | lateral, 0.0)
        self.vel_command_b[env_ids] = velocity

        # 仅混合指令允许航向控制覆盖角速度。
        if self.cfg.heading_command:
            self.heading_target[env_ids] = torch.empty_like(draw).uniform_(*ranges.heading)
            self.is_heading_env[env_ids] = mixed & (torch.rand_like(draw) < self.cfg.rel_heading_envs)


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """Velocity curriculum bounds and probabilities for dedicated motion modes."""

    class_type: type = UniformLevelVelocityCommand
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING

    rel_lateral_envs: float = 0.0
    """Probability of pure lateral motion."""

    rel_turning_envs: float = 0.0
    """Probability of turning in place."""
