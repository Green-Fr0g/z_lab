"""Regression tests for AMP recovery rewards, contact filtering, and velocity curricula."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab.managers import SceneEntityCfg

from z_lab.tasks.amp.config.g1_23.amp_env_cfg import UnitreeG123AmpEnvCfg
from z_lab.tasks.amp.mdp.events import reset_from_motion_data


def test_rewards_switch_only_during_delayed_failure():
    """Healthy recovery-enabled robots retain normal rewards until a failure is pending."""
    cfg = UnitreeG123AmpEnvCfg()
    data = SimpleNamespace(
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]] * 4)),
        body_link_pos_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.8]]] * 4)),
        body_link_lin_vel_w=SimpleNamespace(torch=torch.zeros(4, 1, 3)),
        body_link_ang_vel_w=SimpleNamespace(torch=torch.zeros(4, 1, 3)),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        command_manager=SimpleNamespace(get_command=lambda name: torch.zeros(4, 3)),
        termination_manager=SimpleNamespace(
            _delay_env_mask=torch.tensor([False, True, True, False]),
            _delay_counters=torch.tensor([0, 1, 0, 1]),
        ),
    )
    for name in ("track_anchor_linear_velocity", "track_anchor_angular_velocity", "body_ang_vel_xy_l2"):
        term = getattr(cfg.rewards, name)
        for value in term.params.values():
            if isinstance(value, SceneEntityCfg):
                value.body_ids = [0]
        torch.testing.assert_close(term.func(env, **term.params), torch.tensor([1.0, 0.0, 1.0, 1.0]))


def test_self_collision_penalty_uses_robot_pairs():
    """Ground contact is allowed while a robot pair above the force threshold is penalized."""
    cfg = UnitreeG123AmpEnvCfg()
    term = cfg.rewards.self_collisions
    pair_forces = torch.zeros(2, 4, 3, 3, 3)
    pair_forces[1, 0, 1, 2, 2] = 11.0
    total_forces = pair_forces.sum(dim=3)
    total_forces[:, :, 0, 2] += 100.0
    total_forces[0, 0, 1, 2] += 50.0
    data = SimpleNamespace(
        force_matrix_w_history=SimpleNamespace(torch=pair_forces),
        net_normal_forces_w_history=SimpleNamespace(torch=total_forces),
    )
    env = SimpleNamespace(scene={"contact_forces": SimpleNamespace(data=data)})
    reward = term.weight * term.func(env, **term.params)
    torch.testing.assert_close(reward, torch.tensor([0.0, -0.1]))


def test_recovery_assistance_delays_start_and_decay_without_restarting_on_reset():
    """Delay assistance globally while preserving recovery-only world-up forces."""
    cfg = UnitreeG123AmpEnvCfg().events.recovery_assist
    cfg.params.update(initial_force=400.0, start_steps=100, duration_steps=100)
    cfg.params["asset_cfg"].body_ids = [1]
    composer = SimpleNamespace(set_forces_and_torques_index=Mock())
    asset = SimpleNamespace(permanent_wrench_composer=composer)
    env = SimpleNamespace(
        scene={"robot": asset},
        num_envs=3,
        device="cpu",
        common_step_counter=0,
        amp_recovery_env_mask=torch.tensor([True, False, True]),
    )
    assist = cfg.func(cfg, env)
    for step, magnitude in ((0, 0.0), (99, 0.0), (100, 400.0), (150, 200.0), (200, 0.0), (250, 0.0)):
        env.common_step_counter = step
        assist(env, None, **cfg.params)
        applied = composer.set_forces_and_torques_index.call_args.kwargs
        expected = torch.zeros(3, 1, 3)
        expected[[0, 2], 0, 2] = magnitude
        torch.testing.assert_close(applied["forces"], expected)
        assert applied["is_global"] is True
        assert applied["body_ids"] == [1]
        assert assist.current_force == magnitude

    env.common_step_counter = 150
    assist.reset(torch.tensor([0]))
    applied = composer.set_forces_and_torques_index.call_args.kwargs
    torch.testing.assert_close(applied["forces"], torch.tensor([[[0.0, 0.0, 200.0]]]))
    env.amp_recovery_env_mask[0] = False
    assist.reset(torch.tensor([0]))
    applied = composer.set_forces_and_torques_index.call_args.kwargs
    torch.testing.assert_close(applied["forces"], torch.zeros(1, 1, 3))


def test_shoulder_recovery_height_uses_both_shoulders_and_local_ground():
    cfg = UnitreeG123AmpEnvCfg()
    term = cfg.rewards.track_shoulder_height
    term.params["asset_cfg"].body_ids = [1, 2]
    target = term.params["target_height"]
    positions = torch.zeros(3, 3, 3)
    positions[:, 1:, 2] = torch.tensor([[target - 0.4, target], [target - 0.4, target], [target + 0.6, target + 1.4]])
    data = SimpleNamespace(body_link_pos_w=SimpleNamespace(torch=positions))
    scene = _RewardScene(
        robot=SimpleNamespace(data=data), env_origins=torch.tensor([[0.0, 0.0, 0.0]] * 2 + [[0.0, 0.0, 1.0]])
    )
    env = SimpleNamespace(
        scene=scene,
        termination_manager=SimpleNamespace(
            _delay_env_mask=torch.tensor([True, True, True]),
            _delay_counters=torch.tensor([1, 0, 1]),
        ),
    )
    expected = torch.tensor([-4.0 / 9.0, -torch.inf, 0.0]).exp() * term.params["delay_env_rew_ratio"]
    torch.testing.assert_close(term.func(env, **term.params), expected)
    env.termination_manager = SimpleNamespace()
    assert not term.func(env, **term.params).any()


class _RewardScene(dict):
    def __init__(self, env_origins, **entities):
        super().__init__(entities)
        self.env_origins = env_origins


def test_root_displacement_is_horizontal_and_partial_reset_clears_only_its_history():
    cfg = UnitreeG123AmpEnvCfg()
    term = cfg.rewards.root_xy_movement
    root_height = 0.8
    origins = torch.zeros(4, 3)
    origins[3, 2] = 1.0
    positions = origins.clone()
    positions[3, 2] += root_height
    data = SimpleNamespace(
        root_link_pos_w=SimpleNamespace(torch=positions),
        default_root_pose=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, root_height, 0.0, 0.0, 0.0, 1.0]] * 4)),
    )
    env = SimpleNamespace(
        scene=_RewardScene(robot=SimpleNamespace(data=data), env_origins=origins),
        num_envs=4,
        device="cpu",
        termination_manager=SimpleNamespace(
            _delay_env_mask=torch.ones(4, dtype=torch.bool),
            _delay_counters=torch.tensor([1, 1, 0, 1]),
        ),
    )
    cost = term.func(term, env)
    assert not cost(env, **term.params).any()

    positions[:, 0] += 0.3
    positions[:3, 2] += 0.2
    torch.testing.assert_close(cost(env, **term.params), torch.tensor([0.3, 0.3, 0.0, 0.0]))

    cost.reset(torch.tensor([0]))
    positions[:, 1] += 0.4
    torch.testing.assert_close(cost(env, **term.params), torch.tensor([0.0, 0.4, 0.0, 0.0]))


def test_motion_reset_respects_recovery_split_and_joint_subset(tmp_path):
    for name, height in (("walk", 1.0), ("getup", 2.0)):
        np.savez(
            tmp_path / f"{name}.npz",
            body_names=["other", "root"],
            dof_names=["unused", "right", "left"],
            body_positions=[[[0.0, 0.0, 100.0], [7.0, -3.0, height]]],
            body_rotations=[[[0.0, 0.0, 0.0, 1.0]] * 2],
            body_linear_velocities=[[[0.0, 0.0, 0.0]] * 2],
            body_angular_velocities=[[[0.0, 0.0, 0.0]] * 2],
            dof_positions=[[0.0, height + 2, height + 1]],
            dof_velocities=[[0.0, height + 4, height + 3]],
        )
    asset = SimpleNamespace(
        joint_names=["unused", "left", "right"],
        data=SimpleNamespace(
            soft_joint_pos_limits=SimpleNamespace(torch=torch.tensor([[-10.0, 10.0]]).expand(3, 3, 2))
        ),
        write_root_link_pose_to_sim_index=Mock(),
        write_root_link_velocity_to_sim_index=Mock(),
        write_joint_state_to_sim_index=Mock(),
    )
    selector = SceneEntityCfg("robot")
    selector.joint_ids = [2, 1]
    env = SimpleNamespace(
        scene=_RewardScene(robot=asset, env_origins=torch.tensor([[0.0, 0.0, 0.0]] * 2 + [[1.0, 2.0, 3.0]])),
        num_envs=3,
        device="cpu",
        termination_manager=SimpleNamespace(_delay_env_mask=torch.tensor([True, True, False])),
    )
    env_ids = torch.tensor([2, 0])
    reset_from_motion_data(env, env_ids, str(tmp_path), "root", selector, ("getup",))
    torch.testing.assert_close(env.amp_recovery_env_mask, torch.tensor([True, False, False]))
    writes = asset.write_root_link_pose_to_sim_index.call_args.kwargs
    torch.testing.assert_close(writes["env_ids"], env_ids)
    torch.testing.assert_close(writes["root_pose"][:, :3], torch.tensor([[1.0, 2.0, 4.0], [0.0, 0.0, 2.0]]))
    writes = asset.write_joint_state_to_sim_index.call_args.kwargs
    torch.testing.assert_close(writes["env_ids"], env_ids)
    assert writes["joint_ids"] == [2, 1]
    torch.testing.assert_close(writes["position"], torch.tensor([[3.0, 2.0], [4.0, 3.0]]))
    torch.testing.assert_close(writes["velocity"], torch.tensor([[5.0, 4.0], [6.0, 5.0]]))

    reset_from_motion_data(env, env_ids[:1], str(tmp_path), "root", selector, ("walk",))
    root_pose = asset.write_root_link_pose_to_sim_index.call_args.kwargs["root_pose"]
    torch.testing.assert_close(root_pose[:, 2], torch.tensor([5.0]))
    torch.testing.assert_close(env.amp_recovery_env_mask, torch.tensor([True, False, False]))


def test_velocity_curriculum_reaches_limits_without_compounding():
    """Expand both endpoints by training progress, regardless of reset frequency."""
    cfg = UnitreeG123AmpEnvCfg()
    # Use fixed endpoints and duration to test interpolation independently of task tuning.
    cfg.commands.base_velocity.ranges.lin_vel_x = (-0.5, 1.0)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
    cfg.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
    cfg.commands.base_velocity.limit_ranges.lin_vel_x = (-1.5, 3.0)
    cfg.commands.base_velocity.limit_ranges.lin_vel_y = (-1.0, 1.0)
    cfg.commands.base_velocity.limit_ranges.ang_vel_z = (-1.57, 1.57)
    cfg.curriculum.command_vel.params["velocity_linear"] = {"start_step": 0, "during_steps": 120_000}
    term = SimpleNamespace(cfg=cfg.commands.base_velocity)
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: term),
        common_step_counter=0,
        device="cpu",
    )
    curriculum = cfg.curriculum.command_vel
    update = curriculum.func(curriculum, env)
    cases = (
        (0, ((-0.5, 1.0), (-0.5, 0.5), (-1.0, 1.0))),
        (30_000, ((-0.75, 1.5), (-0.625, 0.625), (-1.1425, 1.1425))),
        (60_000, ((-1.0, 2.0), (-0.75, 0.75), (-1.285, 1.285))),
        (60_000, ((-1.0, 2.0), (-0.75, 0.75), (-1.285, 1.285))),
        (120_000, ((-1.5, 3.0), (-1.0, 1.0), (-1.57, 1.57))),
        (240_000, ((-1.5, 3.0), (-1.0, 1.0), (-1.57, 1.57))),
    )
    for step, expected in cases:
        env.common_step_counter = step
        update(env, [0], **curriculum.params)
        actual = (term.cfg.ranges.lin_vel_x, term.cfg.ranges.lin_vel_y, term.cfg.ranges.ang_vel_z)
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))

    # A separately configured task must use its own endpoints and expansion duration.
    custom_cfg = UnitreeG123AmpEnvCfg()
    term.cfg = custom_cfg.commands.base_velocity
    term.cfg.ranges.lin_vel_x = (-0.5, 1.0)
    term.cfg.limit_ranges.lin_vel_x = (-2.0, 4.0)
    custom_cfg.curriculum.command_vel.params["velocity_linear"] = {"start_step": 0, "during_steps": 100}
    curriculum = custom_cfg.curriculum.command_vel
    update = curriculum.func(curriculum, env)
    env.common_step_counter = 50
    update(env, [0], **curriculum.params)
    assert term.cfg.ranges.lin_vel_x == (-1.25, 2.5)


def test_imu_lin_vel_rotates_site_offset_into_world_lever_arm():
    """IMU linear velocity matches a site sensor offset in the root-link frame."""
    from z_lab.tasks.locomotion.mdp.observations import imu_ang_vel_b, imu_lin_vel_b

    s = 2.0**-0.5
    data = SimpleNamespace(
        root_link_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, s, s]])),
        root_link_lin_vel_w=SimpleNamespace(torch=torch.tensor([[1.0, 0.0, 0.0]])),
        root_link_ang_vel_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 1.0]])),
        root_link_ang_vel_b=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 1.0]])),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    asset_cfg = SimpleNamespace(name="robot")
    # Body +X site is world +Y at 90 deg yaw; omega x r cancels the +X link velocity.
    torch.testing.assert_close(imu_lin_vel_b(env, asset_cfg, offset=(1.0, 0.0, 0.0)), torch.zeros(1, 3))
    torch.testing.assert_close(imu_ang_vel_b(env, asset_cfg), torch.tensor([[0.0, 0.0, 1.0]]))


def test_amp_critic_uses_robot_imu_offsets():
    from z_lab.assets.robots.g1 import G1_IMU_OFFSET
    from z_lab.assets.robots.g1_23 import G1_23DOF_IMU_OFFSET
    from z_lab.assets.robots.dr02 import DR02_IMU_OFFSET
    from z_lab.tasks.amp.config.dr02.amp_env_cfg import DR02AmpEnvCfg
    from z_lab.tasks.amp.config.g1.amp_env_cfg import UnitreeG1AmpEnvCfg

    from z_lab.tasks.locomotion.config.dr02.velocity_env_cfg import DR02VelocityEnvCfg
    from z_lab.tasks.locomotion.config.g1.velocity_env_cfg import UnitreeG1VelocityEnvCfg
    from z_lab.tasks.locomotion.config.g1_23dof.velocity_env_cfg import UnitreeG123VelocityEnvCfg
    from z_lab.tasks.mimic.config.dr02.tracking_env_cfg import DR02MimicEnvCfg
    from z_lab.tasks.mimic.config.g1.tracking_env_cfg import G1MimicEnvCfg
    from z_lab.tasks.mimic.config.g1_23.tracking_env_cfg import G1_23DOFMimicEnvCfg

    cases = (
        (UnitreeG1AmpEnvCfg, G1_IMU_OFFSET),
        (UnitreeG123AmpEnvCfg, G1_23DOF_IMU_OFFSET),
        (DR02AmpEnvCfg, DR02_IMU_OFFSET),
        (UnitreeG1VelocityEnvCfg, G1_IMU_OFFSET),
        (UnitreeG123VelocityEnvCfg, G1_23DOF_IMU_OFFSET),
        (DR02VelocityEnvCfg, DR02_IMU_OFFSET),
        (G1MimicEnvCfg, G1_IMU_OFFSET),
        (G1_23DOFMimicEnvCfg, G1_23DOF_IMU_OFFSET),
        (DR02MimicEnvCfg, DR02_IMU_OFFSET),
    )
    for cfg_cls, offset in cases:
        cfg = cfg_cls()
        assert cfg.observations.critic.base_lin_vel.params["offset"] == offset
        if hasattr(cfg.observations, "policy") and hasattr(cfg.observations.policy, "base_lin_vel"):
            assert cfg.observations.policy.base_lin_vel.params["offset"] == offset


def test_amp_windows_use_strided_frames_and_pad_policy_resets(tmp_path):
    from rsl_rl.storage import AMPLoader, AMPReplayBuffer

    clip_len = 6
    joint_pos = np.arange(clip_len, dtype=np.float32)[:, None]
    joint_vel = np.zeros_like(joint_pos)
    root_pos = np.zeros((clip_len, 2, 3), dtype=np.float32)
    body_pos = np.zeros((clip_len, 2, 3), dtype=np.float32)
    body_pos[:, 1, 0] = np.arange(clip_len, dtype=np.float32)
    rotations = np.zeros((clip_len, 2, 4), dtype=np.float32)
    rotations[..., 3] = 1.0
    for name, length in (("long", clip_len), ("short", 1)):
        np.savez(
            tmp_path / f"{name}.npz",
            fps=50,
            dof_names=["j0"],
            dof_positions=joint_pos[:length],
            dof_velocities=joint_vel[:length],
            body_names=["root", "link"],
            body_positions=body_pos[:length],
            body_rotations=rotations[:length],
            body_linear_velocities=root_pos[:length],
            body_angular_velocities=root_pos[:length],
        )
    feature = {"joints_names": ["j0"], "anchor_name": "root", "body_names": ["link"]}
    loader = AMPLoader(tmp_path, feature, ["j0"], ["root", "link"], num_frames=3, frame_stride=2)
    assert loader.motion_names == ["long"]
    windows = loader.sample(8)
    assert windows.shape == (8, 3, loader.raw_dim)
    # Each expert window contains real strided frames with no repeated padding frame.
    offsets = windows[..., 0] - windows[..., :1, 0]
    torch.testing.assert_close(offsets[:, 1], torch.full((8,), 2.0))
    torch.testing.assert_close(offsets[:, 2], torch.full((8,), 4.0))
    assert loader.feature(windows).shape == (8, 3, loader.observation_dim)

    policy = AMPReplayBuffer(loader.raw_dim, 8, num_frames=2, frame_stride=1)
    for step in range(3):
        policy.insert(torch.full((1, loader.raw_dim), float(step + 1)), torch.tensor([step == 1]))
    assert policy.size == 3
    torch.testing.assert_close(policy._windows[0, :, 0], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(policy._windows[1, :, 0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(policy._windows[2, :, 0], torch.tensor([3.0, 3.0]))
