"""Boundary cases for SSR Table 6 locomotion rewards."""

from types import SimpleNamespace

import torch

from z_lab.tasks.ssr import mdp
from z_lab.tasks.ssr.ssr_env_cfg import RewardsCfg


def _array(values):
    return SimpleNamespace(torch=torch.tensor(values))


def test_locomotion_weights_only():
    assert [term.weight for term in vars(RewardsCfg()).values()] == [
        1.0,
        0.8,
        0.5,
        0.25,
        0.4,
        -0.12,
        -0.06,
        -0.96,
        -0.6,
        -1.8,
        -1.5,
        -6.0,
        -6.0,
        -0.12,
        0.2,
        -1.3,
        -0.2,
        -2.0,
        -2.0,
        0.08,
    ]


def test_joint_costs_use_controlled_means_and_strict_limits():
    data = SimpleNamespace(
        joint_pos=_array([[1.0, -1.1, 10.0]]),
        default_joint_pos=_array([[0.0, 0.0, 0.0]]),
        joint_pos_limits=_array([[[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]]),
        joint_vel=_array([[-2.0, 6.0, 100.0]]),
        joint_vel_limits=_array([[2.0, 3.0, 1.0]]),
        computed_torque=_array([[5.0, -20.0, 100.0]]),
        joint_effort_limits=_array([[10.0, 10.0, 1.0]]),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    torch.testing.assert_close(mdp.joint_vel_l2(env, cfg), torch.tensor([2.5]))
    torch.testing.assert_close(mdp.joint_torque_l2(env, cfg), torch.tensor([2.125]))
    torch.testing.assert_close(mdp.joint_deviation_l1(env, cfg), torch.tensor([1.05]))
    for fn in (mdp.joint_pos_limits, mdp.joint_vel_limits, mdp.joint_torque_limits):
        torch.testing.assert_close(fn(env, cfg), torch.tensor([0.5]))


def test_action_history_partial_reset():
    actions = SimpleNamespace(action=torch.full((2, 2), 2.0), prev_action=torch.ones(2, 2))
    env = SimpleNamespace(action_manager=actions)
    cfg = RewardsCfg().action_smoothness_l2
    term = cfg.func(cfg, env)
    torch.testing.assert_close(mdp.action_rate_l2(env), torch.ones(2))
    torch.testing.assert_close(term(env), torch.zeros(2))
    term.reset([0])
    actions.action.zero_()
    actions.prev_action.zero_()
    torch.testing.assert_close(term(env), torch.tensor([0.0, 1.0]))


def _contact_env():
    data = SimpleNamespace(
        net_forces_w=SimpleNamespace(torch=torch.zeros(2, 2, 3)),
        force_matrix_w=SimpleNamespace(torch=torch.zeros(2, 2, 1, 3)),
        last_air_time=_array([[0.6, 0.3], [0.9, 0.8]]),
    )
    sensor = SimpleNamespace(data=data, compute_first_contact=lambda dt: _array([[True, True], [False, True]]))
    command = torch.ones(2, 3)
    env = SimpleNamespace(
        scene={"contact_forces": sensor},
        command_manager=SimpleNamespace(get_command=lambda name: command),
        step_dt=0.02,
        device="cpu",
        num_envs=2,
    )
    return env, data, command


def test_single_support_inclusive_window_reset_and_standing():
    env, data, command = _contact_env()
    cfg = RewardsCfg().single_support
    cfg.params["sensor_cfg"].body_ids = [0, 1]
    term = cfg.func(cfg, env)
    data.net_forces_w.torch[:, 0, 2] = 5
    torch.testing.assert_close(term(env, **cfg.params), torch.ones(2))
    data.net_forces_w.torch.zero_()
    term.reset([0])
    for _ in range(10):
        torch.testing.assert_close(term(env, **cfg.params), torch.tensor([0.0, 1.0]))
    command[0] = torch.tensor([0.15, 0.0, 0.0])
    torch.testing.assert_close(term(env, **cfg.params), torch.tensor([1.0, 0.0]))


def test_air_time_only_excess_at_first_ground_contact_and_stumble():
    env, data, _ = _contact_env()
    cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1])
    data.net_forces_w.torch[:] = torch.tensor([[3.0, 0.0, 1.0], [4.0, 0.0, 1.0]])
    data.force_matrix_w.torch[1, 1, 0] = data.net_forces_w.torch[1, 1]
    torch.testing.assert_close(mdp.feet_air_time(env, cfg, 0.4), torch.tensor([0.2, 0.0]))
    torch.testing.assert_close(mdp.feet_stumble(env, cfg, 3.0), torch.tensor([1.0, 0.0]))


def test_exponential_rewards_preserve_table_7_scales():
    # Each error produces exponent -1. Vertical speed must not affect planar tracking.
    omega = _array([[0.3, 0.4, 0.5]])
    data = SimpleNamespace(
        root_link_lin_vel_b=_array([[0.3, 0.4, 1.0]]),
        root_ang_vel_b=omega,
        root_link_ang_vel_b=omega,
        projected_gravity_b=_array([[0.1, 0.0, -0.995]]),
        root_link_pos_w=_array([[0.0, 0.0, 1.78]]),
    )
    ground = (torch.ones(1), torch.tensor([True]), torch.tensor([False]))

    class Scene(dict):
        terrain = SimpleNamespace(height_map=SimpleNamespace(query=lambda xy: ground))

    env = SimpleNamespace(
        scene=Scene(robot=SimpleNamespace(data=data)),
        command_manager=SimpleNamespace(get_command=lambda name: torch.zeros(1, 3)),
    )
    cfg = RewardsCfg()
    for term in (
        cfg.track_lin_vel_xy_exp,
        cfg.track_ang_vel_z_exp,
        cfg.orientation_exp,
        cfg.ang_vel_xy_exp,
        cfg.base_height_exp,
    ):
        torch.testing.assert_close(term.func(env, **term.params), torch.tensor([-1.0]).exp())


def test_lateral_distance_uses_linear_shortfall_and_saturates():
    identity = [0.0, 0.0, 0.0, 1.0]
    data = SimpleNamespace(
        root_link_pos_w=_array([[0.0, 0.0, 0.0]] * 2),
        root_link_quat_w=_array([identity] * 2),
        body_link_quat_w=_array([[identity, identity]] * 2),
        body_link_pos_w=_array([[[0.0, 0.0, 0.0], [0.0, y, 0.0]] for y in (0.19, 0.25)]),
    )
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, num_envs=2, device="cpu")
    cfg = RewardsCfg().feet_lateral_distance_exp
    cfg.params["asset_cfg"].body_ids = [0, 1]
    cfg.params["offset"] = (0.0, 0.0, 0.0)
    term = cfg.func(cfg, env)
    torch.testing.assert_close(term(env, **cfg.params), torch.tensor([-1.0, 0.0]).exp())
