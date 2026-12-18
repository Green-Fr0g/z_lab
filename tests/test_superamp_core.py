"""Regression tests for SuperAMP feature loading, recovery rewards, and learners."""

import math
from types import SimpleNamespace

import numpy as np
import torch
from rsl_rl.storage.amp_loader import AMPFeature
from superamp.amp import AMPFeatureCfg, AMPFeatures
from superamp.envs.world_model_env import WorldModelEnv
from superamp.learners import DiscriminatorLearner, DiscriminatorLearnerCfg
from superamp.representations import GenCoordRepresentation
from superamp.storage import ExpertTransitions

from isaaclab.utils.math import matrix_from_quat

from z_lab.tasks.amp.config.g1_23.amp_env_cfg import RECOVERY_CLIP_NAME
from z_lab.tasks.superamp.config.g1_23.agents.superamp_cfg import G1_23DOFSuperAmpGenCoordRunnerCfg
from z_lab.tasks.superamp.config.g1_23.superamp_env_cfg import G1_23DOFSuperAmpGenCoordEnvCfg
from z_lab.tasks.superamp.mdp.rewards import ControlStepJointAccL2


def _feature_reference(T=3, N=5, J=2):
    torch.manual_seed(0)
    positions = torch.randn(T, N, 3)
    quaternions = torch.nn.functional.normalize(torch.randn(T, N, 4), dim=-1)
    linear = torch.randn(T, N, 3)
    angular = torch.randn(T, N, 3)
    dof_pos = torch.randn(T, J)
    dof_vel = torch.randn(T, J)
    joint_names = [f"j{i}" for i in range(J)]
    body_names = [f"b{i}" for i in range(N)]
    raw = torch.cat(
        (
            dof_pos.flatten(1),
            dof_vel.flatten(1),
            positions.flatten(1),
            quaternions.flatten(1),
            linear.flatten(1),
            angular.flatten(1),
        ),
        dim=-1,
    )

    class DummyRepresentation:
        num_joints = J
        default_joint_pos = torch.zeros(J)

        def extract_aux_state(self, state):
            return state

        def represent(self, state):
            return state

        def joint_state(self, rep):
            return torch.cat((dof_pos, dof_vel), dim=-1)

        def world_frame_bodies(self, aux, rep):
            return positions, matrix_from_quat(quaternions), linear, angular

    return (
        raw,
        DummyRepresentation(),
        joint_names,
        body_names,
        dof_pos,
        dof_vel,
        positions,
        quaternions,
        linear,
        angular,
    )


def test_configurable_features_match_local_amp_feature():
    raw, rep, joint_names, body_names, *_ = _feature_reference()
    configs = (
        AMPFeatureCfg(
            joints_names=[joint_names[1], joint_names[0]],
            anchor_name=body_names[1],
            body_names=[body_names[2], body_names[0]],
        ),
        AMPFeatureCfg(anchor_name=body_names[1], body_names=[body_names[2], body_names[0]]),
        AMPFeatureCfg(joints_names=[joint_names[1], joint_names[0]]),
    )
    for feature in configs:
        expected = AMPFeature(feature, joint_names, body_names)(raw)
        actual = AMPFeatures(rep, feature, joint_names, body_names).from_full_state(torch.zeros(raw.shape[0], 1))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_expert_transitions_include_recovery_clip_and_feature_selection(tmp_path):
    frames = 4
    num_bodies = 3
    num_joints = 2
    for name in ("walk", RECOVERY_CLIP_NAME):
        body_positions = np.zeros((frames, num_bodies, 3), dtype=np.float32)
        body_positions[:, :, 2] = 1.0
        body_rotations = np.zeros((frames, num_bodies, 4), dtype=np.float32)
        body_rotations[:, :, 3] = 1.0
        dof_positions = np.zeros((frames, num_joints), dtype=np.float32)
        dof_positions[:, 1] = np.arange(frames)
        np.savez(
            tmp_path / f"{name}.npz",
            fps=50.0,
            dof_names=["left", "right"],
            body_names=["root", "torso", "foot"],
            body_positions=body_positions,
            body_rotations=body_rotations,
            body_linear_velocities=np.zeros((frames, num_bodies, 3), dtype=np.float32),
            body_angular_velocities=np.zeros((frames, num_bodies, 3), dtype=np.float32),
            dof_positions=dof_positions,
            dof_velocities=np.zeros((frames, num_joints), dtype=np.float32),
        )

    feature = AMPFeatureCfg(joints_names=["right"], anchor_name="torso", body_names=["foot"])
    expert = ExpertTransitions(tmp_path, feature, control_dt=0.02, num_frames=2, frame_stride=1)
    assert set(expert.motion_names) == {"walk", RECOVERY_CLIP_NAME}
    assert expert.observation_dim == 2 + 15
    windows = expert.sample(8)
    assert windows.shape == (8, 2, 17)
    assert torch.isfinite(windows).all()


def test_superamp_g1_config_includes_amp_computable_recovery_terms():
    cfg = G1_23DOFSuperAmpGenCoordEnvCfg()
    amp = {
        "is_terminated": -200.0,
        "track_lin_vel_xy": 1.0,
        "track_ang_vel_z": 1.0,
        "track_shoulder_height": 1.0,
        "root_xy_movement": -1.0,
        "body_ang_vel_xy_l2": 0.5,
        "joint_acc_l2": -2.5e-7,
        "action_rate_l2": -0.01,
        "joint_pos_limits": -10.0,
    }
    for name, weight in amp.items():
        assert getattr(cfg.rewards, name).weight == weight
    assert cfg.rewards.track_ang_vel_z.params["std"] == 1.0
    assert cfg.rewards.body_ang_vel_xy_l2.params["std"] == 3.14
    assert cfg.rewards.track_lin_vel_xy.params["delay_env_rew_ratio"] == 0.0
    assert cfg.rewards.track_ang_vel_z.params["delay_env_rew_ratio"] == 0.0
    assert cfg.rewards.body_ang_vel_xy_l2.params["delay_env_rew_ratio"] == 0.0
    assert cfg.rewards.track_shoulder_height.params["target_height"] == 1.089
    assert cfg.rewards.track_shoulder_height.params["delay_env_rew_ratio"] == 2.5
    assert cfg.events.reset_from_motion.params["recovery_motion_names"] == (RECOVERY_CLIP_NAME,)
    assert cfg.events.reset_from_motion.params["motion_dir"]
    assert cfg.events.init_motion_loader.params == {"delay_reset_env_ratio": 0.4, "max_delay_steps": 250}
    assert cfg.terminations.bad_base_height.params["minimum_height"] == 0.5
    assert not hasattr(cfg.events, "recovery_assist")
    assert not hasattr(cfg.curriculum, "recovery_assist_force")

    agent = G1_23DOFSuperAmpGenCoordRunnerCfg()
    assert agent.feature.anchor_name == cfg.anchor_link_name
    assert list(agent.feature.body_names) == list(cfg.amp_body_names)
    assert not hasattr(agent.discriminator, "compile")
    assert agent.discriminator.max_grad_norm == 1.0

    cfg.play_mode()
    assert cfg.events.init_motion_loader.params["delay_reset_env_ratio"] == 1.0


def _make_world_model_env(B=4, N=4, J=2, dt=0.02):
    representation = GenCoordRepresentation(J, torch.zeros(J), dt, 4)
    discriminator = SimpleNamespace(cfg=SimpleNamespace(num_frames=2, frame_stride=1, task_coef=0.75, reward_coef=0.1))
    params = {
        "track_lin_vel_xy": {"std": 1.0, "mask_delay": True, "delay_env_rew_ratio": 0.0, "anchor_index": 1},
        "track_ang_vel_z": {"std": 1.0, "mask_delay": True, "delay_env_rew_ratio": 0.0, "anchor_index": 1},
        "body_ang_vel_xy_l2": {
            "std": 3.14,
            "mask_delay": True,
            "delay_env_rew_ratio": 0.0,
            "body_index": 0,
        },
        "track_shoulder_height": {
            "std": 0.3,
            "target_height": 1.089,
            "shoulder_indices": [2, 3],
            "mask_delay": True,
            "delay_env_rew_ratio": 2.5,
        },
        "root_xy_movement": {"stand_threshold": 0.1, "target_root_height": 0.8},
    }
    weights = {
        "is_terminated": -200.0,
        "track_lin_vel_xy": 1.0,
        "track_ang_vel_z": 1.0,
        "track_shoulder_height": 1.0,
        "root_xy_movement": -1.0,
        "body_ang_vel_xy_l2": 0.5,
        "joint_acc_l2": -2.5e-7,
        "action_rate_l2": -0.01,
        "joint_pos_limits": -10.0,
    }
    env = WorldModelEnv(
        SimpleNamespace(num_actions=J),
        representation,
        SimpleNamespace(buffer_size=10),
        SimpleNamespace(observation_dim=5),
        discriminator,
        batch_size=B,
        horizon=4,
        sim_context_dim=1,
        soft_joint_pos_limits=torch.tensor([[-1.0, 1.0]] * J),
        reward_weights=weights,
        reward_params=params,
        orientation_limit=math.radians(70.0),
        base_height_limit=0.5,
    )
    return env


def test_world_model_reward_matches_amp_anchor_and_recovery_masks():
    env = _make_world_model_env()
    B, N, J = 4, 4, 2
    env.recovery_env = torch.tensor([False, True, False, True])
    yaw = torch.tensor([0.0, math.pi / 2, 0.0, 0.0])
    quat = torch.stack((torch.zeros(B), torch.zeros(B), torch.sin(yaw / 2), torch.cos(yaw / 2)), dim=-1)
    aux = torch.zeros(B, 7)
    aux[:, 2] = 0.8
    aux[:, 3:7] = quat
    aux[2, 2] = 0.4
    aux[3, 2] = 0.4
    aux[3, 3:7] = torch.tensor([0.7071068, 0.0, 0.0, 0.7071068])
    rotations = torch.eye(3).expand(B, N, 3, 3).clone()
    rotations[1, 1] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    positions = torch.zeros(B, N, 3)
    positions[:, 1, 2] = 0.8
    positions[:, 2, 2] = 1.089
    positions[:, 3, 2] = 1.089
    positions[3, 2:4, 2] = 0.5
    linear = torch.zeros(B, N, 3)
    linear[0, 1, 0] = 1.0
    linear[1, 1, 1] = 1.0  # yaw=90deg target for world x command (1, 0, 0)
    linear[2:4, 1, 0] = 1.0
    angular = torch.zeros(B, N, 3)
    joint_state = torch.zeros(B, 2 * J)
    joint_state[2, J:] = 1.2
    env.joint_state = torch.zeros(B, 2 * J)
    env.joint_state[2, J:] = 0.8
    env.last_action = torch.zeros(B, J)
    env._prev_root_xy = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.3, 0.0]])
    goal = torch.zeros(B, 3)
    goal[:, 0] = 1.0
    action = torch.zeros(B, J)
    reward = env._task_reward(aux, joint_state, (positions, rotations, linear, angular), goal, action)
    expected = torch.zeros(B)
    # Healthy rows: linear + angular + body angular rewards.
    expected[0] = 2.5 * 0.02
    expected[1] = 2.5 * 0.02  # torso yaw frame target rotated command
    # Non-recovery failure: tracking unscaled and is_terminated penalty.
    joint_acc = ((1.2 - 0.8) / 0.02) ** 2
    expected[2] = (2.5 - 2.5e-7 * joint_acc - 200.0) * 0.02
    # Recovery delayed failure: tracking suppressed (ratio 0), shoulder 2.5x, root xy cost.
    shoulder = math.exp(-((0.5 - 1.089) ** 2) / 0.3**2) * 2.5
    expected[3] = (shoulder - 0.3) * 0.02
    torch.testing.assert_close(reward, expected, atol=1e-4, rtol=1e-4)

    termination = env._compute_term_prob(aux)
    assert termination[3] == 0.0
    assert termination[2] > 0.85
    assert termination[0] < 1e-2


def test_world_model_warmstart_uses_only_real_past_frames():
    env = object.__new__(WorldModelEnv)
    env.representation = SimpleNamespace(add_proprio_noise=lambda values: values)
    sensor_window = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    pad_mask = torch.tensor([[True, True, False], [True, False, True]])
    past = env._warmstart_past_sensors(sensor_window, pad_mask)
    expected = torch.tensor([[[0.0, 1.0], [0.0, 1.0]], [[8.0, 9.0], [8.0, 9.0]]])
    torch.testing.assert_close(past, expected)


def test_discriminator_learner_cpu_update_and_capture_reset():
    class DummyWindows:
        observation_dim = 6
        num_frames = 2
        frame_stride = 1

        def __init__(self):
            self.data = torch.randn(32, 2, 6)

        def sample(self, batch_size):
            return self.data[torch.randint(len(self.data), (batch_size,))]

    learner = DiscriminatorLearner(6, DiscriminatorLearnerCfg(hidden_dims=(16, 8)))
    assert not hasattr(learner.cfg, "compile")
    before = next(learner.discriminator.parameters()).detach().clone()
    metrics = learner.update(DummyWindows(), DummyWindows(), 4, 2)
    assert set(metrics) == {
        "AMP/loss",
        "AMP/classification_loss",
        "AMP/gradient_penalty",
        "AMP/expert_logit",
        "AMP/policy_logit",
    }
    assert all(torch.isfinite(value) for value in metrics.values())
    assert not torch.equal(before, next(learner.discriminator.parameters()))
    old_capture = learner._captured_update
    learner.optimizer.load_state_dict(learner.optimizer.state_dict())
    assert learner._captured_update is not old_capture
    with learner.frozen():
        assert not learner.discriminator.training
        assert all(not parameter.requires_grad for parameter in learner.discriminator.parameters())
    assert learner.discriminator.training


def test_control_step_joint_acc_uses_control_dt_and_resets_history():
    term = object.__new__(ControlStepJointAccL2)
    term._previous_vel = None
    term._has_previous = torch.zeros(2, dtype=torch.bool)
    data = SimpleNamespace(joint_vel=SimpleNamespace(torch=torch.tensor([[1.0, 2.0], [3.0, 4.0]])))
    env = SimpleNamespace(step_dt=0.02, scene={"robot": SimpleNamespace(data=data)})
    asset_cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    torch.testing.assert_close(term(env, asset_cfg), torch.zeros(2))
    data.joint_vel.torch = torch.tensor([[1.2, 2.4], [3.0, 4.6]])
    expected = torch.tensor([((0.2 / 0.02) ** 2 + (0.4 / 0.02) ** 2), (0.6 / 0.02) ** 2])
    torch.testing.assert_close(term(env, asset_cfg), expected, atol=1e-3, rtol=1e-5)
    term.reset(torch.tensor([0]))
    data.joint_vel.torch = torch.tensor([[5.0, 5.0], [3.1, 4.7]])
    expected = torch.tensor([0.0, 2.0 * (0.1 / 0.02) ** 2])
    torch.testing.assert_close(term(env, asset_cfg), expected, atol=1e-3, rtol=1e-5)
