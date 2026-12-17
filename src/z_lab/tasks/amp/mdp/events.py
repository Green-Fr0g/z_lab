"""AMP expert motion loading and motion-based environment resets."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg, TerminationManager

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionResetManager:
    """Cache name-aligned motion frames and apply batched environment resets."""

    @classmethod
    def init(
        cls,
        env: ManagerBasedRLEnv,
        motion_dir: str,
        root_name: str,
        asset_cfg: SceneEntityCfg,
        recovery_motion_names: tuple[str, ...] = (),
    ) -> tuple[torch.Tensor, int]:
        """Load or reuse frames aligned to the asset and recovery clips."""
        asset: Articulation = env.scene[asset_cfg.name]
        joint_ids = asset_cfg.joint_ids
        joint_names = (
            tuple(asset.joint_names[joint_ids])
            if isinstance(joint_ids, slice)
            else tuple(asset.joint_names[joint_id] for joint_id in joint_ids)
        )
        return cls._load_frames(
            Path(motion_dir).resolve(),
            torch.device(env.device),
            frozenset(recovery_motion_names),
            root_name,
            joint_names,
        )

    @classmethod
    def reset(
        cls,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        motion_dir: str,
        root_name: str,
        asset_cfg: SceneEntityCfg,
        recovery_motion_names: tuple[str, ...] = (),
    ) -> None:
        """Sample uniformly over frames in each reset pool and write the selected states."""
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return

        frames, normal_count = cls.init(env, motion_dir, root_name, asset_cfg, recovery_motion_names)
        delay_mask = getattr(env.termination_manager, "_delay_env_mask", None)
        is_recovery = torch.zeros_like(env_ids, dtype=torch.bool)
        indices = torch.randint(normal_count, env_ids.shape, device=env.device)
        if delay_mask is not None and normal_count < len(frames):
            is_recovery = delay_mask[env_ids]
            recovery_indices = torch.randint(normal_count, len(frames), env_ids.shape, device=env.device)
            indices = torch.where(is_recovery, recovery_indices, indices)

        if not hasattr(env, "amp_recovery_env_mask"):
            env.amp_recovery_env_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.amp_recovery_env_mask[env_ids] = is_recovery

        cls._write_reset_state(env, env_ids, asset_cfg, frames[indices])

    @staticmethod
    def _write_reset_state(
        env: ManagerBasedRLEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, state: torch.Tensor
    ) -> None:
        """Apply sampled root and joint states within the asset's limits."""
        root_pose = state[:, :7].clone()
        root_pose[:, :3] = env.scene.env_origins[env_ids]
        root_pose[:, 2] += state[:, 2]
        joint_pos, joint_vel = state[:, 13:].chunk(2, dim=1)
        asset: Articulation = env.scene[asset_cfg.name]
        limits = asset.data.soft_joint_pos_limits.torch[env_ids][:, asset_cfg.joint_ids]
        joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])
        asset.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        asset.write_root_link_velocity_to_sim_index(root_velocity=state[:, 7:13], env_ids=env_ids)
        asset.write_joint_state_to_sim_index(
            position=joint_pos, velocity=joint_vel, joint_ids=asset_cfg.joint_ids, env_ids=env_ids
        )

    @staticmethod
    @cache
    def _load_frames(
        motion_dir: Path,
        device: torch.device,
        recovery_motion_names: frozenset[str],
        root_name: str,
        joint_names: tuple[str, ...],
    ) -> tuple[torch.Tensor, int]:
        """Pack root state and selected joints once, with ordinary frames before recovery frames."""
        paths = sorted(motion_dir.rglob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"No AMP NPZ files found under {motion_dir}")

        normal, recovery = [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                try:
                    root_id = data["body_names"].tolist().index(root_name)
                    motion_joint_names = data["dof_names"].tolist()
                    joint_ids = [motion_joint_names.index(name) for name in joint_names]
                    frames = np.concatenate(
                        (
                            data["body_positions"][:, root_id],
                            data["body_rotations"][:, root_id],
                            data["body_linear_velocities"][:, root_id],
                            data["body_angular_velocities"][:, root_id],
                            data["dof_positions"][:, joint_ids],
                            data["dof_velocities"][:, joint_ids],
                        ),
                        axis=1,
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid AMP reset data in {path}: {exc}") from exc
                if len(frames):
                    (recovery if path.stem in recovery_motion_names else normal).append(frames)

        normal_count = sum(len(clip) for clip in normal)
        if not normal_count:
            raise ValueError(f"No normal AMP motion frames found under {motion_dir}")
        return torch.as_tensor(np.concatenate(normal + recovery), dtype=torch.float32, device=device), normal_count


def init_motion_loader(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    delay_reset_env_ratio: float = 0.0,
    max_delay_steps: int = 0,
) -> None:
    """Load the reset event's clips and select environments with delayed failure termination."""
    del env_ids
    MotionResetManager.init(env, **env.event_manager.get_term_cfg("reset_from_motion").params)
    num_delay = int(env.num_envs * delay_reset_env_ratio)
    if num_delay and max_delay_steps > 0:
        delay_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        delay_mask[torch.randperm(env.num_envs, device=env.device)[:num_delay]] = True
        env.termination_manager = DelayedTerminationManager(env.termination_manager, delay_mask, max_delay_steps)


def reset_from_motion_data(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    motion_dir: str,
    root_name: str,
    asset_cfg: SceneEntityCfg,
    recovery_motion_names: tuple[str, ...] = (),
) -> None:
    """Sample uniformly over frames in each reset pool and write the selected states."""
    MotionResetManager.reset(env, env_ids, motion_dir, root_name, asset_cfg, recovery_motion_names)


class RecoveryAssistForce(ManagerTermBase):
    """Apply a delayed, linearly decaying world-up force at one link's center of mass.

    Run as a global interval event every control step. The permanent wrench persists through
    all physics substeps. Event-manager resets restore it before the next physics step, after
    the articulation has cleared its wrench buffers and motion reset has selected the clip.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if not math.isfinite(cfg.params["initial_force"]) or cfg.params["initial_force"] < 0.0:
            raise ValueError("Recovery assistance initial_force must be finite and non-negative (N)")
        if cfg.params["duration_steps"] <= 0:
            raise ValueError("Recovery assistance duration_steps must be positive (control steps)")
        if cfg.params["start_steps"] < 0:
            raise ValueError("Recovery assistance start_steps must be non-negative (control steps)")
        asset_cfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._body_ids = asset_cfg.body_ids
        if isinstance(self._body_ids, slice):
            self._body_ids = list(range(self._asset.num_bodies))[self._body_ids]
        if len(self._body_ids) != 1:
            raise ValueError("Recovery assistance must select exactly one link")
        self._forces = torch.zeros((env.num_envs, 1, 3), device=env.device)
        self.current_force = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        initial_force: float,
        duration_steps: int,
        asset_cfg: SceneEntityCfg,
        start_steps: int = 0,
    ) -> None:
        """Refresh recovery-only forces after start_steps global control steps.

        Assistance starts at initial_force (N), then decays to zero over duration_steps
        control steps. Episode resets do not restart either part of the schedule.
        """
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        elapsed_steps = env.common_step_counter - start_steps
        self.current_force = (
            initial_force * max(0.0, 1.0 - elapsed_steps / duration_steps) if elapsed_steps >= 0 else 0.0
        )
        self._forces[env_ids] = 0.0
        recovery_mask = getattr(env, "amp_recovery_env_mask", None)
        if recovery_mask is not None:
            self._forces[env_ids, 0, 2] = recovery_mask[env_ids] * self.current_force
        self._asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._forces[env_ids],
            body_ids=self._body_ids,
            env_ids=env_ids,
            is_global=True,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Restore the scheduled assistance on reset environments without restarting its decay."""
        self(self._env, env_ids, **self.cfg.params)


class DelayedTerminationManager(TerminationManager):
    """Keep selected environments alive briefly after a failure for recovery motions."""

    def __init__(self, base: TerminationManager, delay_env_mask: torch.Tensor, max_delay_steps: int):
        self.__dict__.update(base.__dict__)
        self._delay_env_mask = delay_env_mask
        self._delay_counters = torch.zeros_like(delay_env_mask, dtype=torch.long)
        self._max_delay_steps = max_delay_steps

    def compute(self) -> torch.Tensor:
        dones = super().compute()
        delayed_done = self._delay_env_mask & dones
        self._delay_counters[delayed_done] += 1
        pending = delayed_done & (self._delay_counters < self._max_delay_steps)
        self._terminated_buf[pending] = False
        ready = delayed_done & (self._delay_counters >= self._max_delay_steps)
        self._delay_counters[ready] = 0
        self._delay_counters[self._delay_env_mask & ~dones] = 0
        return self._truncated_buf | self._terminated_buf

    def reset(self, env_ids=None):
        if env_ids is None:
            self._delay_counters.zero_()
        else:
            self._delay_counters[env_ids] = 0
        return super().reset(env_ids)
