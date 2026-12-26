"""SSR reset commands and terrain progression without a physics backend."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from isaaclab.managers import TerminationManager
from isaaclab.terrains import TerrainImporter

from z_lab.tasks.ssr import mdp
from z_lab.tasks.ssr.ssr_env_cfg import CommandsCfg, CurriculumCfg, SceneCfg, TerminationsCfg


@pytest.fixture(scope="module", params=[10, 20])
def grid(request):
    cfg = SceneCfg(num_envs=request.param, env_spacing=0.0).terrain
    generator = cfg.terrain_generator
    generator.num_cols = request.param
    return cfg, generator.class_type(generator)


class Scene(dict):
    @property
    def terrain(self):
        return self["terrain"]


@pytest.fixture
def env(grid):
    cfg, generator = grid
    terrain = TerrainImporter.__new__(TerrainImporter)
    terrain.cfg = cfg
    terrain.column_names = generator.terrain_mesh.metadata["column_names"]
    terrain.terrain_origins = torch.tensor(generator.terrain_origins, dtype=torch.float32)
    terrain.max_terrain_level = len(terrain.terrain_origins)
    terrain.terrain_levels = torch.full((10,), 4)
    repeat = cfg.terrain_generator.num_cols // 10
    terrain.terrain_types = torch.arange(10) * repeat + repeat - 1
    terrain.env_origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    data = SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=terrain.env_origins.clone()),
        heading_w=SimpleNamespace(torch=torch.full((10,), torch.pi / 2)),
    )
    scene = Scene(terrain=terrain, robot=SimpleNamespace(data=data))
    env = SimpleNamespace(num_envs=10, scene=scene, device="cpu", sim=Mock(), step_dt=0.02)
    cfg = CommandsCfg().base_velocity
    cfg.rel_standing_envs = 0.0
    cfg.terrain_ranges["slope_up"].forward_velocity = (-1.0, -1.0)
    command = cfg.class_type(cfg, env)
    command.reset()
    env.command_manager = Mock()
    env.command_manager.get_term.return_value = command
    return env


def test_column_names_follow_placement(grid):
    cfg, generator = grid
    repeat = cfg.terrain_generator.num_cols // 10
    expected = tuple(name for name in cfg.terrain_generator.sub_terrains for _ in range(repeat))
    assert generator.terrain_mesh.metadata["column_names"] == expected


@pytest.mark.parametrize("share", [0.3009, 0.3011])
def test_gap_columns_match_physical_trenches(share):
    cfg = SceneCfg(num_envs=10, env_spacing=0.0).terrain.terrain_generator
    cfg.num_rows = 1
    cfg.sub_terrains = {name: cfg.sub_terrains[name] for name in ("gap", "flat")}
    cfg.sub_terrains["gap"].proportion = share
    cfg.sub_terrains["flat"].proportion = 1 - share
    metadata = cfg.class_type(cfg).terrain_mesh.metadata
    width = cfg.size[1]
    for col, name in enumerate(metadata["column_names"]):
        center_y = (col + 0.5 - cfg.num_cols / 2) * width
        is_gap = any(y0 < center_y < y1 for _, _, y0, y1, _ in metadata["gap_tiles"])
        assert name == ("gap" if is_gap else "flat")


def test_command_held_until_reset(env):
    cmd = env.command_manager.get_term("base_velocity")
    assert cmd.is_omnidirectional.tolist() == [False] * 8 + [True, True]
    assert cmd.command[0, 1].item() == pytest.approx(1.0)
    assert cmd.cfg.resampling_time_range == (10e6, 10e6)
    omni = cmd.command[8:].clone()
    cmd.robot.data.heading_w.torch.zero_()
    cmd.compute(12.0)
    assert (cmd.command_counter == 1).all()
    torch.testing.assert_close(cmd.command[:8, 0], cmd.forward_velocity_w[:8])
    torch.testing.assert_close(cmd.command[8:], omni)
    before = cmd.command.clone()
    cmd.cfg.rel_standing_envs = 1.0
    cmd.reset(torch.tensor([0, 9]))
    cmd.compute(0.02)
    assert not cmd.command[[0, 9]].any()
    assert not cmd.forward_velocity_w[[0, 9]].any()
    torch.testing.assert_close(cmd.command[1:9], before[1:9])


def test_finish_lines_and_bounds(env):
    cmd = env.command_manager.get_term("base_velocity")
    cmd.forward_velocity_w[1:8] = 1
    pos = cmd.robot.data.root_pos_w.torch
    cfg = TerminationsCfg()
    cfg.bad_orientation = cfg.base_contact = cfg.foot_in_gap = None
    env.max_episode_length = 100
    env.episode_length_buf = torch.zeros(10, dtype=torch.long)
    env.termination_manager = TerminationManager(cfg, env)
    params = cfg.terrain_complete.params
    assert not mdp.terrain_complete(env, **params).any()
    # Both slopes spawn at x=4, the other obstacles at x=1.
    pos[0, 0] -= 2.99
    pos[1, 0] += 2.99
    pos[2:8, 0] += 5.99
    pos[8:, 0] += 3.0
    assert not mdp.terrain_complete(env, **params).any()
    pos[0, 0] = cmd.start_x_w[0] - 3
    pos[1, 0] = cmd.start_x_w[1] + 3
    pos[2:8, 0] = cmd.start_x_w[2:8] + 6
    assert mdp.terrain_complete(env, **params).tolist() == [True] * 8 + [False, False]
    cmd.forward_velocity_w[:2].neg_()
    cmd.forward_velocity_w[2] = 0
    assert not mdp.terrain_complete(env, **params)[:3].any()
    assert not mdp.outside_tile(env, "base_velocity", False).any()
    pos[0, 0] -= 1.0
    pos[3, 1] += 2.0
    pos[8, 0] += 1.0
    pos[9, 1] -= 2.0
    env.episode_length_buf[3] = env.max_episode_length
    done = env.termination_manager
    done.compute()
    assert done.terminated.nonzero().flatten().tolist() == [0, 3]
    assert done.get_term("outside_omni").nonzero().flatten().tolist() == [8, 9]
    assert done.time_outs.nonzero().flatten().tolist() == [4, 5, 6, 7, 8, 9]


def test_ankle_drop_only_on_gap_columns(env):
    env.scene["robot"].data.body_link_pos_w = SimpleNamespace(torch=torch.full((10, 2, 3), -0.2))
    feet = SimpleNamespace(name="robot", body_ids=[0, 1])
    cfg = TerminationsCfg().foot_in_gap
    term = cfg.func(cfg, env)
    assert term(env, feet, 0.1).nonzero().flatten().tolist() == [5]


def test_progression_on_episode_end(env):
    cmd = env.command_manager.get_term("base_velocity")
    t = env.scene.terrain
    env.episode_length_buf = torch.full((10,), 100)
    cmd.forward_velocity_w[:8] = torch.tensor([-1.0, -1.0, 0.5, 0.49, 0.5, 0.0, 1.0, 1.0])
    cmd.is_standing_env[5] = True
    cmd.robot.data.root_pos_w.torch[1, 0] += 1.2  # Wrong direction on reverse slope.
    cmd.robot.data.root_pos_w.torch[4, 0] += 0.5  # Exactly half of one metre.
    terms = {key: torch.zeros(10, dtype=torch.bool) for key in ("time_out", "terrain_complete")}
    terms["terrain_complete"][[0, 6, 7]] = True
    terms["time_out"][1:6] = True
    failed = torch.zeros(10, dtype=torch.bool)
    failed[[6, 7]] = True
    env.termination_manager = SimpleNamespace(
        dones=torch.ones_like(failed), terminated=failed, get_term=terms.__getitem__
    )
    mean = mdp.terrain_levels_ssr(env, slice(None), **CurriculumCfg().terrain_levels.params)
    assert t.terrain_levels[:8].tolist() == [5, 3, 3, 4, 4, 4, 3, 3]
    assert mean == t.terrain_levels[:8].float().mean()
    torch.testing.assert_close(t.env_origins, t.terrain_origins[t.terrain_levels, t.terrain_types])
    # Initial and manual resets must not apply a stale result a second time.
    env.episode_length_buf[0] = 0
    env.termination_manager.dones[1] = False
    mdp.terrain_levels_ssr(env, torch.tensor([0, 1]), **CurriculumCfg().terrain_levels.params)
    assert t.terrain_levels[:2].tolist() == [5, 3]
