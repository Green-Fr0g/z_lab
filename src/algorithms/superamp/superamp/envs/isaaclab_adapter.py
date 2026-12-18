"""Read SuperAMP transitions and randomization context from Isaac Lab tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from superamp.kinematics import RobotModel, load_robot_model
from superamp.representations import PROPRIO_OBS_TERMS
from superamp.storage import ExpertTransitions

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_EXP_REWARD_NAMES = ("track_lin_vel_xy", "track_ang_vel_z", "body_ang_vel_xy_l2")
_TASK_REWARD_NAMES = (
    "is_terminated",
    *_EXP_REWARD_NAMES,
    "track_shoulder_height",
    "root_xy_movement",
    "joint_acc_l2",
    "action_rate_l2",
    "joint_pos_limits",
)


class IsaacLabSuperAmpAdapter:
    """Adapt the registered manager-based task to the SuperAMP data contract."""

    def __init__(self, env: ManagerBasedRLEnv) -> None:
        self.env = env.unwrapped
        self.action_term = self.env.action_manager.get_term("joint_pos")
        self.device = torch.device(self.env.device)
        self.num_envs = self.env.num_envs
        self.num_actions = self.action_term.action_dim
        self.joint_ids = self.action_term._joint_ids
        self.robot = self.env.scene[self.action_term.cfg.asset_name]
        if not self.env.cfg.compute_final_obs:
            raise ValueError("SuperAMP collection requires compute_final_obs")

        self.observation_dims: dict[str, int] = {}
        group_dims = self.env.observation_manager.group_obs_dim
        for name in ("actor", "full_state", "goal", "amp"):
            dims = group_dims.get(name)
            if not isinstance(dims, tuple) or len(dims) != 1:
                raise ValueError(f"SuperAMP requires a flat {name!r} observation group")
            self.observation_dims[name] = dims[0]

    def _robot_prim(self):
        from isaaclab.sim.utils.queries import find_first_matching_prim

        robot_prim = find_first_matching_prim(self.robot.cfg.prim_path, stage=self.env.scene.stage)
        if robot_prim is None:
            raise ValueError(f"No robot prim found for {self.robot.cfg.prim_path!r}")
        return robot_prim

    def load_robot_model(self) -> RobotModel:
        """Read the task's robot from the composed scene in action and tracking order."""
        robot = self.robot
        body_names = self.env.cfg.full_state_body_names
        if robot.is_fixed_base or not body_names or body_names[0] != robot.body_names[0]:
            raise ValueError("The first tracked link must match the simulator's floating root link")
        return load_robot_model(self._robot_prim(), self.action_term._joint_names, body_names)

    def load_full_robot_model(self) -> RobotModel:
        """Read the complete robot link tree for raw AMP observations."""
        robot = self.robot
        if robot.is_fixed_base:
            raise ValueError("AMP raw observations require a floating-root robot")
        raw_bodies = self.raw_body_names()
        root = raw_bodies[0]
        ordered_bodies = [root, *(name for name in raw_bodies if name != root)]
        return load_robot_model(self._robot_prim(), self.action_term._joint_names, ordered_bodies)

    def raw_joint_names(self) -> list[str]:
        """Return complete robot joint names in asset order."""
        return list(self.robot.joint_names)

    def raw_body_names(self) -> list[str]:
        """Return complete robot link names in asset order."""
        return list(self.robot.body_names)

    def observations(self) -> dict[str, torch.Tensor]:
        """Read the manager observations and snapshot the xyzw full and raw states."""
        observations = self.env.obs_buf
        return {
            "amp": observations["amp"].clone(),
            "full_state": observations["full_state"].clone(),
            "actor": observations["actor"],
            "goal": observations["goal"],
        }

    def validate_proprio_layout(self) -> int:
        """Check that the task exposes the proprioception synthesized by the model."""
        manager = self.env.observation_manager
        widths = (3, 3, self.num_actions, self.num_actions, self.num_actions)
        term_dims = [(width,) for width in widths]
        if (
            tuple(manager.active_terms["actor"]) != PROPRIO_OBS_TERMS
            or manager.group_obs_term_dim["actor"] != term_dims
        ):
            raise ValueError("Unexpected SuperAMP actor observation terms or widths")
        robot = self.robot
        joint_names = list(self.action_term._joint_names)
        for name in ("joint_pos", "joint_vel"):
            asset_cfg = getattr(self.env.cfg.observations.actor, name).params["asset_cfg"]
            _, resolved_names = robot.find_joints(asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order)
            if list(resolved_names) != joint_names:
                raise ValueError(f"Actor {name} joints must follow action order")
        return sum(widths)

    def validate_full_state_layout(self, representation: str, width: int) -> None:
        """Check that the selected representation matches the task's full state."""
        if representation == "gencoord":
            expected = 13 + 2 * self.num_actions
            asset_cfg = self.env.cfg.observations.full_state.state.params["asset_cfg"]
            _, names = self.robot.find_joints(asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order)
            if list(names) != list(self.action_term._joint_names):
                raise ValueError("GenCoord state joints must follow action order")
        elif representation == "maxcoord":
            expected = 13 * len(self.env.cfg.full_state_body_names)
            asset_cfg = self.env.cfg.observations.full_state.state.params["asset_cfg"]
            _, names = self.robot.find_bodies(asset_cfg.body_names, preserve_order=asset_cfg.preserve_order)
            if list(names) != list(self.env.cfg.full_state_body_names):
                raise ValueError("MaxCoord state links must follow the configured body order")
        else:
            raise ValueError(f"Unknown SuperAMP representation {representation!r}")
        if width != expected:
            raise ValueError(f"Invalid {representation} full-state width {width}, expected {expected}")

    def previous_actions(self) -> torch.Tensor:
        """Return the raw actions that produced the current observation."""
        return self.env.action_manager.action.clone()

    def sim_context(self) -> torch.Tensor:
        """Normalize realized physics parameters in the configured randomization ranges."""
        events = self.env.cfg.events
        friction_range = events.foot_friction.params["friction_range"]
        com_ranges = events.base_com.params["com_range"]
        bias_range = events.encoder_bias.params["bias_range"]
        friction = self.env.supermimic_foot_friction[:, :1]
        com_offset = self.env.supermimic_com_offset
        encoder_bias = self.env.supermimic_encoder_bias[:, self.joint_ids]
        context = torch.cat(
            (
                self._normalize(friction, friction_range),
                torch.cat(
                    [
                        self._normalize(com_offset[:, axis : axis + 1], com_ranges[key])
                        for axis, key in enumerate(("x", "y", "z"))
                    ],
                    dim=-1,
                ),
                self._normalize(encoder_bias, bias_range),
            ),
            dim=-1,
        )
        return context

    def encoder_bias_context(self, context_dim: int) -> tuple[slice, float, float]:
        """Return the columns and inverse normalization for encoder bias in policy order."""
        bounds = self.env.cfg.events.encoder_bias.params["bias_range"]
        scale, midpoint = self._normalization_parameters(bounds)
        return slice(context_dim - self.num_actions, context_dim), scale, midpoint

    def action_scale_offset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Read action scaling and default joint target offset from the manager."""
        scale = self._expand_action_parameter(self.action_term._scale)
        offset = self._expand_action_parameter(self.action_term._offset)
        return scale, offset

    def default_joint_pos(self) -> torch.Tensor:
        """Read default positions in action joint order."""
        return self.robot.data.default_joint_pos.torch[0, self.joint_ids].clone()

    def default_joint_vel(self) -> torch.Tensor:
        """Read default velocities in action joint order."""
        return self.robot.data.default_joint_vel.torch[0, self.joint_ids]

    def soft_joint_pos_limits(self) -> torch.Tensor:
        """Read soft joint limits in action joint order."""
        return self.robot.data.soft_joint_pos_limits.torch[0, self.joint_ids].clone()

    def reward_weights(self) -> dict[str, float]:
        """Return all task reward weights used by the world-model reward."""
        manager = self.env.reward_manager
        return {name: float(manager.get_term_cfg(name).weight) for name in _TASK_REWARD_NAMES}

    def reward_params(self) -> dict[str, dict]:
        """Resolve task reward parameters in world-model joint and body order."""
        manager = self.env.reward_manager
        params: dict[str, dict] = {}
        for name in _EXP_REWARD_NAMES:
            cfg = manager.get_term_cfg(name)
            params[name] = {
                "std": float(cfg.params["std"]),
                "mask_delay": bool(cfg.params.get("mask_delay", False)),
                "delay_env_rew_ratio": float(cfg.params.get("delay_env_rew_ratio", 1.0)),
            }
        for name in ("track_lin_vel_xy", "track_ang_vel_z"):
            cfg = manager.get_term_cfg(name)
            params[name]["anchor_index"] = self._tracked_body_index(cfg.params["anchor_cfg"])
        body_cfg = manager.get_term_cfg("body_ang_vel_xy_l2").params["body_cfg"]
        params["body_ang_vel_xy_l2"]["body_index"] = self._tracked_body_index(body_cfg)

        shoulder_cfg = manager.get_term_cfg("track_shoulder_height")
        shoulder_asset_cfg = shoulder_cfg.params["asset_cfg"]
        shoulder_indices = [
            self._tracked_body_index_from_id(body_id, "track_shoulder_height")
            for body_id in self._body_ids(shoulder_asset_cfg)
        ]
        params["track_shoulder_height"] = {
            "std": float(shoulder_cfg.params["std"]),
            "target_height": float(shoulder_cfg.params["target_height"]),
            "shoulder_indices": shoulder_indices,
            "mask_delay": bool(shoulder_cfg.params.get("mask_delay", False)),
            "delay_env_rew_ratio": float(shoulder_cfg.params.get("delay_env_rew_ratio", 1.0)),
        }
        root_term = manager.get_term_cfg("root_xy_movement")
        root_height = self.robot.data.default_root_pose.torch[:, 2] - self.env.scene.env_origins[:, 2]
        params["root_xy_movement"] = {
            "stand_threshold": float(root_term.params["stand_threshold"]),
            "target_root_height": float(root_height.mean().item()),
        }
        return params

    def base_height_limit(self) -> float | None:
        """Return the configured bad-base-height termination threshold, if enabled."""
        term = getattr(self.env.cfg.terminations, "bad_base_height", None)
        if term is None:
            return None
        return float(term.params["minimum_height"])

    def expert_transitions(
        self,
        feature: Any,
        *,
        num_frames: int = 2,
        frame_stride: int = 1,
        exclude_motion_names: tuple[str, ...] = (),
    ) -> ExpertTransitions:
        """Load discriminator examples using the task's expert motion directory and feature config."""
        event = getattr(self.env.cfg.events, "reset_from_motion", None)
        if event is None:
            raise ValueError("SuperAMP expert transitions require the reset_from_motion event")
        motion_dir = event.params["motion_dir"]
        if not motion_dir:
            raise ValueError("SuperAMP reset_from_motion motion_dir is not configured")
        return ExpertTransitions(
            motion_dir,
            feature,
            self.raw_joint_names(),
            self.raw_body_names(),
            control_dt=self.env.step_dt,
            num_frames=num_frames,
            frame_stride=frame_stride,
            device=self.device,
            exclude_motion_names=exclude_motion_names,
        )

    def _body_ids(self, asset_cfg: Any) -> list[int]:
        body_ids = asset_cfg.body_ids
        if isinstance(body_ids, slice):
            return list(range(len(self.robot.body_names)))[body_ids]
        if isinstance(body_ids, torch.Tensor):
            return body_ids.tolist()
        return list(body_ids)

    def _tracked_body_index(self, asset_cfg: Any) -> int:
        return self._tracked_body_index_from_id(self._body_ids(asset_cfg)[0], str(asset_cfg))

    def _tracked_body_index_from_id(self, body_id: int, term_name: str) -> int:
        body_name = self.robot.body_names[body_id]
        try:
            return list(self.env.cfg.full_state_body_names).index(body_name)
        except ValueError as error:
            raise ValueError(
                f"Reward {term_name!r} references link {body_name!r} missing from full_state_body_names"
            ) from error

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step simulation and return observations, rewards, and termination causes."""
        _, rewards, terminated, truncated, extras = self.env.step(actions)
        return self.observations(), rewards, terminated, truncated, extras

    @classmethod
    def _normalize(cls, values: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
        scale, midpoint = cls._normalization_parameters(bounds)
        return (values - midpoint) / scale

    @staticmethod
    def _normalization_parameters(bounds: tuple[float, float]) -> tuple[float, float]:
        lower, upper = bounds
        midpoint = (lower + upper) * 0.5
        half_width = (upper - lower) * 0.5
        scale = half_width if half_width > 1e-3 else 1.0
        return scale, midpoint

    def _expand_action_parameter(self, value: float | torch.Tensor) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            values = value[0] if value.ndim > 1 else value
            return values.to(device=self.device, dtype=torch.float32).clone()
        return torch.full((self.num_actions,), float(value), device=self.device)
