"""Velocity commands for structured SSR terrain traversal."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class TerrainVelocityRangeCfg:
    """Velocity ranges for one terrain family.

    For obstacle terrains: set ``forward_velocity`` and ``heading``.
    For flat ground: set ``lin_vel_x``, ``lin_vel_y``, and ``ang_vel_z``.
    """

    # obstacle terrain fields
    forward_velocity: tuple[float, float] | None = None
    heading: tuple[float, float] | None = None
    # omnidirectional-mode fields
    lin_vel_x: tuple[float, float] | None = None
    lin_vel_y: tuple[float, float] | None = None
    ang_vel_z: tuple[float, float] | None = None


@configclass
class SSRVelocityCommandCfg(CommandTermCfg):
    """Terrain-aligned commands with body-frame omnidirectional commands on flat ground."""

    class_type: type[SSRVelocityCommand] | str = "{DIR}.commands:SSRVelocityCommand"
    asset_name: str = "robot"
    terrain_ranges: dict[str, TerrainVelocityRangeCfg] = MISSING  # type: ignore[assignment]
    heading_ang_vel_limit: tuple[float, float] = (-1.2, 1.2)
    heading_control_stiffness: float = 1.0
    rel_standing_envs: float = 0.0


class SSRVelocityCommand(CommandTerm):
    """Track world-X traversal commands on obstacles and body-frame commands on flat ground."""

    cfg: SSRVelocityCommandCfg

    def __init__(self, cfg: SSRVelocityCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.terrain = env.scene["terrain"]
        if not self.terrain.column_names:
            raise ValueError("SSRVelocityCommand requires a column-based terrain curriculum.")
        if not 0.0 <= cfg.rel_standing_envs <= 1.0:
            raise ValueError("rel_standing_envs must be in [0, 1].")

        # Each row holds either [world speed, heading, unused] or [vx, vy, yaw rate].
        limits, omni = [], []
        for name in self.terrain.column_names:
            if name not in cfg.terrain_ranges:
                raise ValueError(f"Missing SSR command ranges for {name}.")
            ranges = cfg.terrain_ranges[name]
            traversal = (ranges.forward_velocity, ranges.heading)
            body = (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
            if None not in traversal and body == (None, None, None):
                limits.append((*traversal, (0.0, 0.0)))
                omni.append(False)
            elif None not in body and traversal == (None, None):
                limits.append(body)
                omni.append(True)
            else:
                raise ValueError(f"Set exactly one complete command mode for {name}.")
            if any(low > high for low, high in limits[-1]):
                raise ValueError(f"Invalid velocity or heading interval for {name}.")
        self._limits = torch.tensor(limits, device=self.device, dtype=torch.float32)
        self._omni = torch.tensor(omni, device=self.device)
        self.vel_command_b = torch.zeros((self.num_envs, 3), device=self.device)
        self.forward_velocity_w = torch.zeros(self.num_envs, device=self.device)
        self.heading_target = torch.zeros_like(self.forward_velocity_w)
        self.start_x_w = torch.zeros_like(self.forward_velocity_w)
        self.is_omnidirectional = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_standing_env = torch.zeros_like(self.is_omnidirectional)

    @property
    def command(self) -> torch.Tensor:
        """Return the desired base-frame velocity [vx, vy, yaw_rate]."""
        return self.vel_command_b

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: torch.Tensor | slice):
        columns = self.terrain.terrain_types[env_ids]
        omni = self._omni[columns]
        low, high = self._limits[columns].unbind(-1)
        samples = torch.lerp(low, high, torch.rand_like(low))
        standing = torch.rand(columns.shape, device=self.device) < self.cfg.rel_standing_envs
        samples.masked_fill_(standing[:, None], 0.0)
        self.is_standing_env[env_ids] = standing
        self.is_omnidirectional[env_ids] = omni
        self.start_x_w[env_ids] = self.robot.data.root_pos_w.torch[env_ids, 0]
        self.forward_velocity_w[env_ids] = samples[:, 0].masked_fill(omni, 0.0)
        self.heading_target[env_ids] = samples[:, 1].masked_fill(omni, 0.0)
        self.vel_command_b[env_ids] = samples
        # Initial reset observes commands before the first CommandManager.compute().
        self._update_command(env_ids)

    def _update_command(self, env_ids: torch.Tensor | slice = slice(None)):
        yaw = self.robot.data.heading_w.torch[env_ids]
        speed = self.forward_velocity_w[env_ids]
        error = math_utils.wrap_to_pi(self.heading_target[env_ids] - yaw)
        rate = (self.cfg.heading_control_stiffness * error).clamp(*self.cfg.heading_ang_vel_limit)
        traversal = torch.stack((speed * yaw.cos(), -speed * yaw.sin(), rate), dim=-1)
        keep = self.is_omnidirectional[env_ids] | self.is_standing_env[env_ids]
        self.vel_command_b[env_ids] = torch.where(keep[:, None], self.vel_command_b[env_ids], traversal)
