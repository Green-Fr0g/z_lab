"""Ground contact timing for flat locomotion."""

from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from z_lab.tasks.locomotion import mdp
from z_lab.tasks.locomotion.locomotion_env_cfg import ObservationsCfg, RewardsCfg


@pytest.fixture
def env():
    internal = torch.zeros(2, 4, 2, 1, 3)
    internal[:, :, 0, 0, 2] = 15.0
    total = internal.sum(dim=3)
    sensor = SimpleNamespace(
        net_forces_w_history=SimpleNamespace(torch=total),
        force_matrix_w_history=SimpleNamespace(torch=internal),
        net_forces_w=SimpleNamespace(torch=total[:, 0]),
        force_matrix_w=SimpleNamespace(torch=internal[:, 0]),
    )
    robot = SimpleNamespace(
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 2, 4)),
        body_link_pos_w=SimpleNamespace(torch=torch.full((2, 2, 3), 0.05)),
    )

    class Scene(dict):
        env_origins = torch.zeros(2, 3)

    return SimpleNamespace(
        num_envs=2,
        device="cpu",
        physics_dt=0.005,
        cfg=SimpleNamespace(decimation=4),
        common_step_counter=0,
        episode_length_buf=torch.ones(2, dtype=torch.long),
        scene=Scene(robot=SimpleNamespace(data=robot), contact_forces=SimpleNamespace(data=sensor)),
        command_manager=SimpleNamespace(get_command=lambda name: torch.ones(2, 3)),
    )


def test_ground_contact_after_self_contact(env):
    sensor = SceneEntityCfg("contact_forces")
    air = mdp.FootAirTime(ObservationsCfg().critic.foot_air_time, env)
    swing = mdp.FeetSwingHeight(RewardsCfg().foot_swing_height, env)
    impact = mdp.SoftLanding(RewardsCfg().soft_landing, env)
    swing_args = (env, SceneEntityCfg("robot"), sensor, (0.0, 0.0, 0.0), 0.1, 0.05)

    env.common_step_counter += 1
    assert not mdp.foot_contact(env, sensor).any()
    torch.testing.assert_close(air(env, sensor), torch.full((2, 2), 0.02))
    assert not impact(env, sensor, 0.05).any()
    assert not swing(*swing_args).any()

    # Left foot keeps touching another link while landing. Right foot briefly touches down.
    env.common_step_counter += 1
    total = env.scene["contact_forces"].data.net_forces_w_history.torch
    total[0, :, 0, 2] += torch.tensor([50.0, 65.0, 120.0, 0.0])
    total[1, 2, 1, 2] = 80.0
    torch.testing.assert_close(impact(env, sensor, 0.05), torch.tensor([120.0, 80.0]))
    torch.testing.assert_close(swing(*swing_args), torch.tensor([0.25, 0.25]))
    torch.testing.assert_close(mdp.foot_contact(env, sensor), torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    torch.testing.assert_close(air(env, sensor), torch.tensor([[0.0, 0.04], [0.04, 0.01]]))

    # Continuous stance across a control-step boundary must not cause a second touchdown.
    env.common_step_counter += 1
    total[0, :, 0, 2] = 65.0
    total[1, :, 1, 2] = 0.0
    assert not impact(env, sensor, 0.05).any()
    assert not swing(*swing_args).any()
    air(env, sensor)
    air.reset([0])
    torch.testing.assert_close(air(env, sensor), torch.tensor([[0.0, 0.0], [0.06, 0.03]]))


@pytest.mark.parametrize("ids", [torch.tensor([1], dtype=torch.int32), slice(1, 2), [1], torch.tensor([False, True])])
def test_foot_state_reset_only_clears_selected_environments(env, ids):
    air = mdp.FootAirTime(ObservationsCfg().critic.foot_air_time, env)
    swing = mdp.FeetSwingHeight(RewardsCfg().foot_swing_height, env)
    impact = mdp.SoftLanding(RewardsCfg().soft_landing, env)
    buffers = (air.air_time, swing.peak, swing.was_grounded, impact.was_grounded)
    for buffer in buffers:
        buffer.fill_(1)

    air.reset(ids)
    swing.reset(ids)
    impact.reset(ids)
    for buffer in buffers:
        assert buffer[0].all()
        assert not buffer[1].any()

    air.reset()
    swing.reset()
    impact.reset()
    for buffer in buffers:
        assert not buffer.any()
