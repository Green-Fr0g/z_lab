"""Differentiable velocity-tracking rollout over a learned world model."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from superamp.models import Dynamics
from superamp.representations import StateRepresentation
from superamp.storage import ReplayBuffer
from superamp.utils.math import small_matmul

if TYPE_CHECKING:
    from superamp.amp import AMPFeatures, AMPStateEncoder
    from superamp.learners.discriminator_learner import DiscriminatorLearner


class WorldModelRollout:
    """Own the learned transition state shared by training and playback."""

    def __init__(self, dynamics: Dynamics, representation: StateRepresentation) -> None:
        self.dynamics = dynamics
        self.representation = representation

    def reset_dynamics(
        self,
        full_state: torch.Tensor,
        sim_ctx: torch.Tensor,
        last_action: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """Initialize from simulation, optionally replacing only the specified rows."""
        if env_ids is None:
            self.aux_state = self.representation.extract_aux_state(full_state).detach().clone()
            self.rep_state = self.representation.represent(full_state).detach().clone()
            self.sim_ctx = sim_ctx.detach().clone()
            self.last_action = last_action.detach().clone()
        else:
            state = full_state[env_ids]
            self.aux_state[env_ids] = self.representation.extract_aux_state(state).detach()
            self.rep_state[env_ids] = self.representation.represent(state).detach()
            self.sim_ctx[env_ids] = sim_ctx[env_ids].detach()
            self.last_action[env_ids] = last_action[env_ids].detach()

    def _predict_state(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dynamics(self.rep_state, action, self.aux_state, self.sim_ctx)

    def advance_dynamics(self, action: torch.Tensor) -> None:
        """Advance the learned state by one simulator control step."""
        self.aux_state, self.rep_state = self._predict_state(action)
        self.last_action = action.detach().clone()


class WorldModelEnv(WorldModelRollout):
    """Train velocity control against predicted task and AMP rewards."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: StateRepresentation,
        replay_buffer: ReplayBuffer,
        amp_features: AMPFeatures,
        raw_encoder: AMPStateEncoder,
        discriminator: DiscriminatorLearner,
        batch_size: int,
        horizon: int,
        sim_context_dim: int,
        soft_joint_pos_limits: torch.Tensor,
        reward_weights: dict[str, float],
        reward_params: dict[str, dict],
        orientation_limit: float,
        termination_softness: float = 0.05,
        base_height_limit: float | None = None,
        *,
        history_length: int = 1,
        include_critic: bool = True,
    ) -> None:
        if termination_softness <= 0.0:
            raise ValueError("termination_softness must be positive")
        if not 1 <= history_length <= replay_buffer.buffer_size:
            raise ValueError("history_length must be in [1, buffer_size]")
        super().__init__(dynamics, representation)
        self.replay_buffer = replay_buffer
        self.amp_features = amp_features
        self.raw_encoder = raw_encoder
        self.discriminator = discriminator
        self.batch_size = batch_size
        self.horizon = horizon
        self.history_length = history_length
        self.include_critic = include_critic
        self.sim_context_dim = sim_context_dim
        self.soft_joint_pos_limits = soft_joint_pos_limits
        self.reward_weights = reward_weights
        self.reward_params = reward_params
        self.orientation_cosine = math.cos(orientation_limit)
        self.base_height_limit = None if base_height_limit is None else float(base_height_limit)
        self.termination_softness = termination_softness
        self._extract_reward_params()
        amp_cfg = discriminator.cfg
        self.amp_history_length = (amp_cfg.num_frames - 1) * amp_cfg.frame_stride
        self._start_history_length = max(self.history_length, self.amp_history_length)
        self.task_coef = amp_cfg.task_coef
        max_task_reward = representation.dt * sum(max(weight, 0.0) for weight in reward_weights.values())
        self.max_step_reward = self.task_coef * max_task_reward + (1.0 - self.task_coef) * amp_cfg.reward_coef

    def _extract_reward_params(self) -> None:
        """Cache scalar reward parameters so rollout code stays graph safe."""
        params = self.reward_params
        for name, prefix in (("track_lin_vel_xy", "lin"), ("track_ang_vel_z", "ang")):
            entry = params.get(name, {})
            setattr(self, f"_{prefix}_std", float(entry.get("std", 1.0)))
            setattr(self, f"_{prefix}_anchor", int(entry.get("anchor_index", 0)))
        body = params.get("body_ang_vel_xy_l2", {})
        self._body_std = float(body.get("std", 1.0))
        self._body_index = int(body.get("body_index", 0))
        self._terminated_enabled = "is_terminated" in self.reward_weights

    def get_observations(self) -> TensorDict:
        """Build observations for the velocity actor and optional critic."""
        observations = {"actor": self._sensor_history(), "goal": self._goal_obs}
        if self.include_critic:
            observations["critic"] = self._critic_obs()
        return TensorDict(observations, batch_size=[self.batch_size])

    def _build_task_goals(self) -> None:
        """Select the recorded (vx, vy, yaw rate) command for the current rollout step."""
        self._goal_obs = self.goal_window[:, self.goal_step]

    @property
    def num_actions(self) -> int:
        return self.dynamics.num_actions

    @property
    def critic_input_dim(self) -> int:
        return (
            self.representation.rep_state_dim
            + 3
            + self.sim_context_dim
            + self.num_actions
            + self.amp_history_length * self.amp_features.observation_dim
        )

    def reset(self, initial_states: TensorDict | None = None) -> TensorDict:
        """Initialize a rollout from replay or a caller-provided batch."""
        batch = self.sample_initial_states() if initial_states is None else initial_states
        self.aux_state, self.rep_state = self._unpack_initial_states(batch)
        self.joint_state = self.representation.joint_state(self.rep_state)
        self.last_action = batch["prev_action"].detach()
        self.sim_ctx = batch["sim_ctx"]
        self._on_reset(batch)
        return self.get_observations()

    def step(self, action: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        """Advance model state and return observations, reward, and soft termination."""
        self.aux_state, self.rep_state, self.joint_state, reward, termination = self._wm_step(action)
        self.last_action = action
        self._compute_commands()
        if self.history_length > 1:
            self._past_sensors = torch.cat((self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)), dim=1)
        self._latest_sensor = self._synth_sensor()
        return self.get_observations(), reward, termination

    def _synth_sensor(self) -> torch.Tensor:
        return self.representation.compute_actor_sensor(
            self.rep_state,
            self.sim_ctx,
            aux_state=self.aux_state,
            joint_state=self.joint_state,
            last_action=self.last_action,
            noisy=True,
        )

    def _sensor_history(self) -> torch.Tensor:
        latest = self._latest_sensor.unsqueeze(1)
        if self.history_length == 1:
            return latest
        return torch.cat((self._past_sensors, latest), dim=1)

    def _critic_obs(self) -> torch.Tensor:
        amp_features = self.amp_features(self.amp_history)
        return torch.cat(
            (self.rep_state, self._goal_obs, self.sim_ctx, self.last_action, amp_features.flatten(1)), dim=-1
        )

    def _failure_prob(self, aux_state: torch.Tensor) -> torch.Tensor:
        up_z = 1.0 - 2.0 * aux_state[:, 3:5].square().sum(-1)
        probability = torch.sigmoid((self.orientation_cosine - up_z) / self.termination_softness)
        if self.base_height_limit is not None:
            height_probability = torch.sigmoid((self.base_height_limit - aux_state[:, 2]) / self.termination_softness)
            probability = 1.0 - (1.0 - probability) * (1.0 - height_probability)
        return probability

    def _failure_mask(self, aux_state: torch.Tensor) -> torch.Tensor:
        up_z = 1.0 - 2.0 * aux_state[:, 3:5].square().sum(-1)
        failed = up_z < self.orientation_cosine
        if self.base_height_limit is not None:
            failed = failed | (aux_state[:, 2] < self.base_height_limit)
        return failed

    def _wm_step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score the predicted state against the current goal and advance AMP history."""
        next_aux, next_rep = self._predict_state(action)
        next_joint_state = self.representation.joint_state(next_rep)
        bodies = self.representation.world_frame_bodies(next_aux, next_rep)
        task_reward = self._task_reward(next_aux, next_joint_state, bodies, self._goal_obs, action)
        next_raw = self.raw_encoder.from_bodies(next_aux, next_joint_state, bodies)
        amp_window = torch.cat((self.amp_history, next_raw.unsqueeze(1)), dim=1)
        amp_reward = self.discriminator.reward(self.amp_features(amp_window[:, :: self.discriminator.cfg.frame_stride]))
        reward = self.task_coef * task_reward + (1.0 - self.task_coef) * amp_reward
        termination = self._compute_term_prob(next_aux)
        self.last_amp_window = amp_window
        self.amp_history = amp_window[:, 1:]
        return next_aux, next_rep, next_joint_state, reward, termination

    def _compute_term_prob(self, next_aux: torch.Tensor) -> torch.Tensor:
        return self._failure_prob(next_aux)

    def _on_reset(self, batch: TensorDict) -> None:
        self.goal_window = batch["goal_window"]
        self.goal_step = 0
        self._update_goal()
        state_history = batch["state_window"][:, -self.amp_history_length :]
        self.amp_history = self.raw_encoder.from_full_state(state_history)
        if self.history_length > 1:
            self._past_sensors = self._warmstart_past_sensors(
                batch["sensor_window"][:, -self.history_length :], batch["pad_mask"][:, -self.history_length :]
            )
        self._latest_sensor = self._synth_sensor()

    def _compute_commands(self) -> None:
        self.goal_step += 1
        self._update_goal()

    def _update_goal(self) -> None:
        self._build_task_goals()

    def sample_initial_states(self) -> TensorDict:
        """Sample rollout starts, causal histories, and recorded velocity goals."""
        return self.replay_buffer.sample_rollout(self._start_history_length, self.horizon, self.batch_size)

    def _warmstart_past_sensors(self, sensor_window: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        noisy = self.representation.add_proprio_noise(sensor_window[:, :-1].detach())
        pad = pad_mask[:, :-1]
        first_real = (~pad).int().argmax(dim=1)
        oldest = noisy[torch.arange(noisy.shape[0], device=noisy.device), first_real]
        return torch.where(pad.unsqueeze(-1), oldest.unsqueeze(1), noisy)

    def _unpack_initial_states(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        state = batch["state"]
        return self.representation.extract_aux_state(state).detach(), self.representation.represent(state).detach()

    def _task_reward(
        self,
        aux_state: torch.Tensor,
        joint_state: torch.Tensor,
        bodies: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        goal: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        _, rotations, linear, angular = bodies

        anchor_rot = rotations[:, self._lin_anchor]
        cos_yaw = anchor_rot[:, 0, 0]
        sin_yaw = anchor_rot[:, 1, 0]
        yaw_norm = torch.sqrt(cos_yaw.square() + sin_yaw.square()).clamp_min(1e-8)
        cos_yaw = cos_yaw / yaw_norm
        sin_yaw = sin_yaw / yaw_norm
        target_x = cos_yaw * goal[:, 0] - sin_yaw * goal[:, 1]
        target_y = sin_yaw * goal[:, 0] + cos_yaw * goal[:, 1]
        target_w = torch.stack((target_x, target_y, torch.zeros_like(target_x)), dim=-1)
        lin_error = (target_w - linear[:, self._lin_anchor, :]).square().sum(-1)
        lin_reward = torch.exp(-lin_error / self._lin_std**2)

        ang_anchor = rotations[:, self._ang_anchor]
        ang_w = angular[:, self._ang_anchor, :]
        ang_b = small_matmul(ang_anchor.transpose(-1, -2), ang_w.unsqueeze(-1)).squeeze(-1)
        ang_error = (ang_w[:, 2] - goal[:, 2]).square() + ang_b[:, :2].square().sum(-1)
        ang_reward = torch.exp(-ang_error / self._ang_std**2)

        body_rot = rotations[:, self._body_index]
        body_ang_vel_b = small_matmul(body_rot.transpose(-1, -2), angular[:, self._body_index].unsqueeze(-1)).squeeze(
            -1
        )
        body_ang_error = body_ang_vel_b[:, :2].square().sum(-1)
        body_ang_reward = torch.exp(-body_ang_error / self._body_std**2)

        joints, joint_vel = joint_state.split(self.representation.num_joints, dim=-1)
        prev_joint_vel = self.joint_state[:, self.representation.num_joints :]
        joint_acc = (joint_vel - prev_joint_vel) / self.representation.dt
        lower, upper = self.soft_joint_pos_limits.unbind(-1)
        joint_error = ((lower - joints).clamp_min(0.0) + (joints - upper).clamp_min(0.0)).sum(-1)

        terms: dict[str, torch.Tensor] = {
            "track_lin_vel_xy": lin_reward,
            "track_ang_vel_z": ang_reward,
            "body_ang_vel_xy_l2": body_ang_reward,
            "joint_acc_l2": joint_acc.square().sum(-1),
            "action_rate_l2": (action - self.last_action).square().sum(-1),
            "joint_pos_limits": joint_error,
        }
        if self._terminated_enabled:
            failure_probability = self._failure_prob(aux_state)
            failed = self._failure_mask(aux_state).to(failure_probability.dtype)
            terms["is_terminated"] = failed + (failure_probability - failure_probability.detach())
        else:
            terms["is_terminated"] = torch.zeros_like(lin_reward)
        return self.representation.dt * sum(
            self.reward_weights[name] * value for name, value in terms.items() if name in self.reward_weights
        )
