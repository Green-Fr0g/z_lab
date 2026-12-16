"""Velocity curriculum behavior at environment resets."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import CurriculumTermCfg

from z_lab.tasks.locomotion import mdp
from z_lab.tasks.locomotion.locomotion_env_cfg import CommandsCfg, CurriculumCfg


@pytest.fixture
def env():
    command = SimpleNamespace(cfg=CommandsCfg().base_velocity)
    return SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: command),
        common_step_counter=0,
        max_episode_length=1000,
        max_episode_length_s=20.0,
    )


def test_linear_uses_initial_bounds_and_stops_at_limits(env):
    term = CurriculumTermCfg(
        func=mdp.commands_vel_linear,
        params={"command_name": "base_velocity", "velocity_linear": {"start_step": 100, "during_steps": 5000 * 24}},
    )
    update = term.func(term, env)
    assert update(env, [0], **term.params)["progress"] == 0.0

    env.common_step_counter = 60100
    for _ in range(2):
        state = update(env, [0], **term.params)
        assert state["progress"] == 0.5
        assert state["lin_vel_x_min"] == -1.5
        assert state["lin_vel_x_max"] == 2.0
        assert state["ang_vel_z_max"] == 0.6

    env.common_step_counter = 121000
    state = update(env, [0], **term.params)
    assert state["progress"] == 1.0
    assert state["lin_vel_x_max"] == 3.0


def test_step_applies_skipped_stages_and_preserves_omitted_axes(env):
    term = CurriculumTermCfg(
        func=mdp.commands_vel_step,
        params={
            "command_name": "base_velocity",
            "velocity_stages": [{"step": 10, "lin_vel_x": (-1.5, 2.0)}, {"step": 20, "ang_vel_z": (-0.7, 0.7)}],
        },
    )
    update = term.func(term, env)
    assert update(env, [0], **term.params)["lin_vel_x_max"] == 1.0
    env.common_step_counter = 20
    state = update(env, [0], **term.params)
    assert state["lin_vel_x_max"] == 2.0
    assert state["lin_vel_y_max"] == 1.0
    assert state["ang_vel_z_max"] == 0.7


def test_reward_checks_reset_subset_at_intervals_and_caps_expansion(env):
    term = CurriculumTermCfg(
        func=mdp.commands_vel_reward,
        params={"command_name": "base_velocity", "velocity_reward": {"threshold_ratio": 0.8, "delta": 0.3}},
    )
    update = term.func(term, env)
    env.reward_manager = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(weight=2.0),
        _episode_sums={
            "track_linear_velocity": torch.tensor([40.0, 0.0]),
            "track_angular_velocity": torch.tensor([0.0, 40.0]),
        },
    )
    env.common_step_counter = 1001
    state = update(env, [0], **term.params)
    assert state["lin_vel_x_max"] == 1.3
    assert state["lin_vel_y_max"] == 1.0
    assert state["ang_vel_z_max"] == 0.5

    env.common_step_counter = 2000
    assert update(env, [1], **term.params) == state
    env.common_step_counter = 2001
    state = update(env, [1], **term.params)
    assert state["lin_vel_x_max"] == 1.3
    assert state["ang_vel_z_max"] == 0.7


def test_configured_curriculum_initializes(env):
    term = CurriculumCfg().command_vel
    assert term.params["command_name"] == "base_velocity"
    update = term.func(term, env)
    assert "lin_vel_x_max" in update(env, [0], **term.params)


def test_step_rejects_out_of_order_stages(env):
    term = CurriculumTermCfg(
        func=mdp.commands_vel_step,
        params={"command_name": "base_velocity", "velocity_stages": [{"step": 20}, {"step": 10}]},
    )
    with pytest.raises(ValueError, match="ordered by step"):
        term.func(term, env)
