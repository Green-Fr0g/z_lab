"""全身动作模仿指令模块。

`MotionCommand` 负责参考动作采样、时间步推进以及机器人状态重置。动作 NPZ 的帧率
需要与环境控制步一致，即 `fps * step_dt == 1`。`pose_range` 中位置单位为米、角度
单位为弧度；`velocity_range` 中线速度单位为 m/s、角速度单位为 rad/s；
`joint_position_range` 单位为弧度。

自适应采样参数：`adaptive_kernel_size` 是失败分布平滑核窗口，`adaptive_lambda`
是核权重衰减率，`adaptive_uniform_ratio` 是均匀探索比例，`adaptive_alpha` 是
失败统计的指数移动平均系数。`sampling_mode` 支持 `adaptive`（按失败分布自适应
采样）、`uniform`（全帧均匀采样）和 `start`（固定从第 0 帧开始）。可参考
`tasks/mimic/tracking_env_cfg.py` 中的完整 `MotionCommandCfg` 配置示例。
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _as_str_list(values) -> list[str]:
    """Convert npz name arrays to a list of strings."""
    return [str(name) for name in np.asarray(values).tolist()]


def _index_by_names(available: Sequence[str], requested: Sequence[str], kind: str) -> list[int]:
    """Map requested names onto a motion-file name list."""
    lookup = {name: index for index, name in enumerate(available)}
    missing = [name for name in requested if name not in lookup]
    if missing:
        raise ValueError(
            f"Motion {kind} names {missing} were not found in the motion file. "
            f"Available {kind} names: {list(available)}"
        )
    return [lookup[name] for name in requested]


def _value(value):
    """Return a tensor from an Isaac Lab 3.0 proxy array or a plain tensor."""
    return value.torch if hasattr(value, "torch") else value


class MotionLoader:
    def __init__(self, motion_file: str, body_names: Sequence[str] | None = None, device: str = "cpu"):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file, allow_pickle=True)

        self.fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        if self.fps <= 0.0:
            raise ValueError(f"Motion file '{motion_file}' has a non-positive fps: {self.fps}")
        self.root_link_name = (
            str(np.asarray(data["root_link_name"]).reshape(-1)[0]) if "root_link_name" in data else None
        )
        self.joint_pos = torch.tensor(data["dof_positions"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["dof_velocities"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_positions"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_rotations"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_linear_velocities"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_angular_velocities"], dtype=torch.float32, device=device)
        self.time_step_total = self.joint_pos.shape[0]

        self.motion_body_names = _as_str_list(data["body_names"]) if "body_names" in data else []
        if self.motion_body_names and len(self.motion_body_names) != self._body_pos_w.shape[1]:
            raise ValueError(
                f"Motion file '{motion_file}' has {len(self.motion_body_names)} body_names "
                f"but body_positions has {self._body_pos_w.shape[1]} bodies."
            )
        requested_body_names = list(body_names) if body_names is not None else list(self.motion_body_names)
        if not self.motion_body_names:
            if len(requested_body_names) != self._body_pos_w.shape[1]:
                raise ValueError(
                    f"Motion file '{motion_file}' has no body_names and contains {self._body_pos_w.shape[1]} bodies, "
                    f"but the task requested {len(requested_body_names)}."
                )
            self.motion_body_names = requested_body_names
        if not requested_body_names:
            raise ValueError(f"At least one body name is required, got: {requested_body_names}")
        if self.root_link_name is not None:
            if self.root_link_name not in requested_body_names:
                raise ValueError(
                    f"Motion file '{motion_file}' root link '{self.root_link_name}' "
                    f"was not requested in body_names: {requested_body_names}"
                )
            self.root_body_index = requested_body_names.index(self.root_link_name)
        else:
            self.root_body_index = 0
        self._body_indexes = torch.tensor(
            _index_by_names(self.motion_body_names, requested_body_names, "body"),
            dtype=torch.long,
            device=device,
        )

        self.joint_names = _as_str_list(data["dof_names"]) if "dof_names" in data else []
        if self.joint_names and len(self.joint_names) != self.joint_pos.shape[1]:
            raise ValueError(
                f"Motion file '{motion_file}' has {len(self.joint_names)} dof_names "
                f"but dof_positions has {self.joint_pos.shape[1]} joints."
            )

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        body_indexes = self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0]
        self.body_indexes = torch.as_tensor(_value(body_indexes), dtype=torch.long, device=self.device)

        self.motion = self._load_motion()
        if self.motion.time_step_total < 2:
            raise ValueError(
                f"Motion file '{self.cfg.motion_file}' needs at least two frames, got {self.motion.time_step_total}."
            )
        if not math.isclose(self.motion.fps * env.step_dt, 1.0, rel_tol=1e-5):
            raise ValueError(
                f"Motion file '{self.cfg.motion_file}' is {self.motion.fps:g} Hz, expected {1.0 / env.step_dt:g} Hz."
            )
        self._align_motion_joints_to_robot()
        joint_indexes = self.robot.find_joints(self.cfg.joint_names, preserve_order=True)[0]
        self.joint_indexes = torch.as_tensor(_value(joint_indexes), dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        # Isaac Lab 3.0 stores quaternions in xyzw order.
        self.body_quat_relative_w[:, :, 3] = 1.0

        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()
        axes = ("x", "y", "z", "roll", "pitch", "yaw")
        self.pose_bounds = torch.tensor(
            [self.cfg.pose_range.get(axis, (0.0, 0.0)) for axis in axes], device=self.device, dtype=torch.float32
        )
        self.velocity_bounds = torch.tensor(
            [self.cfg.velocity_range.get(axis, (0.0, 0.0)) for axis in axes], device=self.device, dtype=torch.float32
        )

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    def _load_motion(self) -> MotionLoader:
        return MotionLoader(self.cfg.motion_file, body_names=self.cfg.body_names, device=self.device)

    def _align_motion_joints_to_robot(self):
        """Reorder motion joints to the live robot joint order."""
        if not self.motion.joint_names:
            if self.motion.joint_pos.shape[1] != len(self.robot.joint_names):
                raise ValueError(
                    "Motion file has no joint_names and its joint count does not match the robot articulation."
                )
            self.motion.joint_names = list(self.robot.joint_names)
            return
        joint_indexes = torch.tensor(
            _index_by_names(self.motion.joint_names, list(self.robot.joint_names), "joint"),
            dtype=torch.long,
            device=self.device,
        )
        self.motion.joint_pos = self.motion.joint_pos[:, joint_indexes]
        self.motion.joint_vel = self.motion.joint_vel[:, joint_indexes]
        self.motion.joint_names = list(self.robot.joint_names)

    @property
    def command(self) -> torch.Tensor:
        """Reference joint positions and velocities in the configured policy joint order."""
        return torch.cat([self.joint_pos[:, self.joint_indexes], self.joint_vel[:, self.joint_indexes]], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return _value(self.robot.data.joint_pos)

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return _value(self.robot.data.joint_vel)

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_pos_w)[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_quat_w)[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_lin_vel_w)[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_ang_vel_w)[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_pos_w)[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_quat_w)[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_lin_vel_w)[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return _value(self.robot.data.body_link_ang_vel_w)[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def _start_sampling(self, env_ids: Sequence[int]):
        self.time_steps[env_ids] = 0
        self.metrics["sampling_entropy"][:] = 0.0
        self.metrics["sampling_top1_prob"][:] = 1.0
        self.metrics["sampling_top1_bin"][:] = 0.0

    def _uniform_sampling(self, env_ids: Sequence[int]):
        self.time_steps[env_ids] = torch.randint(0, self.motion.time_step_total, (len(env_ids),), device=self.device)
        self.metrics["sampling_entropy"][:] = 1.0
        self.metrics["sampling_top1_prob"][:] = 1.0 / self.bin_count
        self.metrics["sampling_top1_bin"][:] = 0.5

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # Sample
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        total_probability = sampling_probabilities.sum()
        uniform_probabilities = torch.full_like(sampling_probabilities, 1.0 / self.bin_count)
        sampling_probabilities = torch.where(
            total_probability > 0, sampling_probabilities / total_probability, uniform_probabilities
        )

        count = len(env_ids)
        sampled_bins = torch.multinomial(sampling_probabilities, count, replacement=True)

        self.time_steps[env_ids] = (
            (sampled_bins + sample_uniform(0.0, 1.0, (count,), device=self.device))
            / self.bin_count
            * (self.motion.time_step_total - 1)
        ).long()

        # Metrics
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else torch.ones_like(H)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids) == 0:
            return
        if self.cfg.sampling_mode == "adaptive":
            self._adaptive_sampling(env_ids)
        elif self.cfg.sampling_mode == "uniform":
            self._uniform_sampling(env_ids)
        elif self.cfg.sampling_mode == "start":
            self._start_sampling(env_ids)
        else:
            raise ValueError(f"Unsupported motion sampling mode: '{self.cfg.sampling_mode}'.")

        root_index = self.motion.root_body_index
        root_pos = self.body_pos_w[env_ids, root_index].clone()
        root_ori = self.body_quat_w[env_ids, root_index].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, root_index].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, root_index].clone()

        count = len(env_ids)
        rand_samples = sample_uniform(self.pose_bounds[:, 0], self.pose_bounds[:, 1], (count, 6), device=self.device)
        root_pos += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori = quat_mul(orientations_delta, root_ori)
        rand_samples = sample_uniform(
            self.velocity_bounds[:, 0], self.velocity_bounds[:, 1], (count, 6), device=self.device
        )
        root_lin_vel += rand_samples[:, :3]
        root_ang_vel += rand_samples[:, 3:]

        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids].clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = _value(self.robot.data.soft_joint_pos_limits)[env_ids]
        joint_pos = torch.clip(joint_pos, soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1])
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
        self.robot.write_root_link_pose_to_sim_index(root_pose=torch.cat([root_pos, root_ori], dim=-1), env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat([root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids
        )

        # Reset 路径不会执行 CommandManager.compute，需要在这里刷新相对参考姿态，
        # 否则首步奖励和 ee_body_pos 终止条件会使用旧的或全零的参考。
        reference_pos, reference_quat = self.aligned_body_poses()
        self.body_pos_relative_w[env_ids] = reference_pos[env_ids]
        self.body_quat_relative_w[env_ids] = reference_quat[env_ids]

    def _update_command(self):
        # 刚在同一控制步内 reset 的环境保持采样帧，否则其余环境推进一帧。
        self.time_steps += (self._env.episode_length_buf > 0).to(self.time_steps.dtype)
        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        self._resample_command(env_ids)

        self.body_pos_relative_w, self.body_quat_relative_w = self.aligned_body_poses()

        if self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count.lerp_(self._current_bin_failed, self.cfg.adaptive_alpha)
        self._current_bin_failed.zero_()

    def aligned_body_poses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Align reference poses to the live anchor's XY and yaw at the current frame."""
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        return (
            delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat),
            quat_mul(delta_ori_w, self.body_quat_w),
        )

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str = MISSING
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING
    joint_names: list[str] = [".*"]
    """Joint names or patterns selecting the command observation, in policy order.

    Motion data used for simulation resets and metrics retains the full robot joint order.
    """

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    sampling_mode: Literal["adaptive", "uniform", "start"] = "adaptive"
    """参考帧采样方式：adaptive 按失败分布采样，uniform 全帧均匀采样，start 从第 0 帧开始。"""

    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
