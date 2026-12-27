"""SSR startup calibration, reset and control-step latency."""

import math
import re
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import warp as wp

from isaaclab.utils.warp import ProxyArray

from z_lab.tasks.ssr.ssr_env_cfg import ActionsCfg, CommandsCfg, EventsCfg, SceneCfg


def test_dynamics_separate_base_and_links():
    cfg = EventsCfg()
    for base, links in ((cfg.add_base_mass, cfg.link_mass), (cfg.base_com, cfg.link_com)):
        assert base.mode == links.mode == "startup"
        for name in ("pelvis", "base_link", "body", "torso_link", "right_ankle_roll_link"):
            is_base = name in ("pelvis", "base_link", "body")
            assert bool(re.fullmatch(base.params["asset_cfg"].body_names, name)) == is_base
            assert bool(re.fullmatch(links.params["asset_cfg"].body_names, name)) != is_base
    assert cfg.push_robot.interval_range_s == (12.0, 12.0)
    assert cfg.push_robot.params["velocity_range"] == {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}


def test_motor_limit_randomization_uses_nominal_values():
    limits = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    robot = SimpleNamespace(data=SimpleNamespace(joint_effort_limits=SimpleNamespace(torch=limits)))
    robot.write_joint_effort_limit_to_sim_index = Mock()
    env = SimpleNamespace(scene={"robot": robot})
    cfg = EventsCfg().motor_strength
    term = cfg.func(cfg, env)
    limits.mul_(2)
    ids = torch.tensor([1])
    term(env, ids, cfg.params["asset_cfg"], (0.8, 0.8))
    call = robot.write_joint_effort_limit_to_sim_index.call_args.kwargs
    torch.testing.assert_close(call["env_ids"], ids)
    torch.testing.assert_close(call["limits"], torch.tensor([[24.0, 32.0]]))


def test_camera_mount_and_fov_are_relative_to_nominal_calibration():
    cfg = SceneCfg(num_envs=2, env_spacing=0.0).depth_camera
    cfg.offset.pos = (0.06, 0.0, 0.03)
    camera = SimpleNamespace(
        cfg=cfg,
        _offset_pos_wp=wp.zeros(2, dtype=wp.vec3f, device="cpu"),
        _offset_quat_wp=wp.zeros(2, dtype=wp.quatf, device="cpu"),
        set_intrinsic_matrices=Mock(),
    )
    env = SimpleNamespace(scene={"depth_camera": camera}, device="cpu")
    term = EventsCfg().depth_camera
    ids = torch.tensor([1])
    for _ in range(2):
        term.func(env, ids, term.params["sensor_cfg"], (0.01, 0.01), (0.0, 0.0), (math.radians(1),) * 2)
    torch.testing.assert_close(wp.to_torch(camera._offset_pos_wp), torch.tensor([[0.0, 0.0, 0.0], [0.07, 0.01, 0.04]]))
    torch.testing.assert_close(wp.to_torch(camera._offset_quat_wp)[1], torch.tensor(cfg.offset.rot))
    k = camera.set_intrinsic_matrices.call_args.args[0][0]
    expected = torch.tensor([32 / math.tan(math.radians(44)), 18 / math.tan(math.radians(29.5))])
    torch.testing.assert_close(k.diagonal()[:2], expected)
    torch.testing.assert_close(k[:2, 2], torch.tensor([32.0, 18.0]))


def test_partial_reset_uses_actual_column_and_new_origin():
    class Scene(dict):
        terrain = SimpleNamespace(column_names=("flat", "slope_down", "flat"), terrain_types=torch.tensor([1, 0, 2]))
        env_origins = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

    default = torch.tensor([[0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
    robot = Mock()
    robot.data.default_root_pose.torch = default
    robot.data.default_root_vel.torch = torch.zeros(3, 6)
    env = SimpleNamespace(scene=Scene(robot=robot), cfg=SimpleNamespace(commands=CommandsCfg()), device="cpu")
    cfg = EventsCfg().reset_base
    cfg.params["omni_yaw_range"] = (math.pi, math.pi)
    term = cfg.func(cfg, env)
    ids = torch.tensor([2, 0])
    term(env, ids, **cfg.params)
    call = robot.write_root_pose_to_sim_index.call_args.kwargs
    torch.testing.assert_close(call["env_ids"], ids)
    torch.testing.assert_close(call["root_pose"][:, :3], env.scene.env_origins[ids] + default[ids, :3])
    torch.testing.assert_close(call["root_pose"][:, 5:], torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    assert robot.write_root_velocity_to_sim_index.call_args.kwargs["root_velocity"].shape == (2, 6)


def test_control_delay_preserves_raw_action_and_clears_only_reset_envs():
    cfg = ActionsCfg().joint_position
    cfg.joint_names = ["knee"]
    cfg.scale = 0.5
    robot = Mock(num_joints=1)
    robot.find_joints.return_value = (ProxyArray(wp.zeros(1, dtype=wp.int32, device="cpu")), cfg.joint_names)
    robot.data.default_joint_pos.torch = torch.full((3, 1), 0.25)
    env = SimpleNamespace(num_envs=3, scene={"robot": robot}, device="cpu")
    action = cfg.class_type(cfg, env)
    action.delay.set_time_lag(torch.tensor([0, 1, 2], dtype=torch.int32))
    for step, expected in enumerate(([1, 0, 0], [2, 1, 0], [3, 2, 1]), start=1):
        inputs = torch.full((3, 1), float(step))
        action.process_actions(inputs)
        torch.testing.assert_close(action.raw_actions, inputs)
        torch.testing.assert_close(action.processed_actions[:, 0], 0.25 + 0.5 * torch.tensor(expected))
        for _ in range(4):
            action.apply_actions()
        assert (action.delay.num_pushes == step).all()
    action.reset(torch.tensor([1]))
    action.delay.set_time_lag(torch.tensor([0, 1, 2], dtype=torch.int32))
    action.process_actions(torch.full((3, 1), 4.0))
    torch.testing.assert_close(action.processed_actions[:, 0], torch.tensor([2.25, 0.25, 1.25]))
