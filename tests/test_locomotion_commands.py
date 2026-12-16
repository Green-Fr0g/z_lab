"""Flat locomotion command sampling."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from z_lab.tasks.locomotion.locomotion_env_cfg import CommandsCfg


def test_velocity_modes_follow_current_ranges():
    cfg = CommandsCfg().base_velocity
    cfg.debug_vis = False
    env = SimpleNamespace(num_envs=16384, device="cpu", scene={"robot": None}, sim=Mock())
    term = cfg.class_type(cfg, env)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for ranges in (cfg.ranges, cfg.limit_ranges):
            cfg.ranges = ranges
            term._resample_command(slice(None))
            term._update_command()
            x, y, yaw = term.command.unbind(dim=1)
            standing = (x == 0) & (y == 0) & (yaw == 0)
            lateral = (x == 0) & (y != 0) & (yaw == 0)
            turning = (x == 0) & (y == 0) & (yaw != 0)
            mixed = (x != 0) & (y != 0) & (yaw != 0)
            assert (standing | lateral | turning | mixed).all()
            assert standing.float().mean().item() == pytest.approx(cfg.rel_standing_envs, abs=0.01)
            assert lateral.float().mean().item() == pytest.approx(cfg.rel_lateral_envs, abs=0.01)
            assert turning.float().mean().item() == pytest.approx(cfg.rel_turning_envs, abs=0.01)
            assert y[lateral].abs().max().item() == pytest.approx(ranges.lin_vel_y[1], abs=0.01)
            assert yaw[turning].abs().max().item() == pytest.approx(ranges.ang_vel_z[1], abs=0.01)


def test_velocity_mode_probabilities_cannot_exceed_one():
    cfg = CommandsCfg().base_velocity
    cfg.rel_lateral_envs = 0.6
    cfg.rel_turning_envs = 0.5
    with pytest.raises(ValueError, match="sum to at most 1"):
        cfg.class_type(cfg, Mock())


@pytest.mark.parametrize(
    ("lateral", "turning", "expected"),
    [(1.0, 0.0, [0.0, 0.4, 0.0]), (0.0, 1.0, [0.0, 0.0, -0.3])],
)
def test_partial_resampling_preserves_pure_commands_with_heading(lateral, turning, expected):
    cfg = CommandsCfg().base_velocity
    cfg.debug_vis = False
    cfg.heading_command = True
    cfg.ranges.heading = (1.0, 1.0)
    cfg.ranges.lin_vel_y = (0.4, 0.4)
    cfg.ranges.ang_vel_z = (-0.3, -0.3)
    cfg.rel_standing_envs = 0.0
    cfg.rel_lateral_envs = lateral
    cfg.rel_turning_envs = turning
    robot = Mock()
    robot.data.heading_w.torch = torch.zeros(4)
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": robot}, sim=Mock())
    term = cfg.class_type(cfg, env)
    term.vel_command_b.fill_(0.2)
    ids = torch.tensor([1, 3])
    term.is_heading_env[ids] = True
    term._resample_command(ids)
    term._update_command()
    torch.testing.assert_close(term.command[ids], torch.tensor([expected, expected]))
    torch.testing.assert_close(term.command[[0, 2]], torch.full((2, 3), 0.2))
