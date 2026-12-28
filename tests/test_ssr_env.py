"""G1 SSR registration, playback and shared height queries."""

from types import SimpleNamespace

import gymnasium as gym
import torch

from isaaclab_tasks.utils import load_cfg_from_registry

from z_lab.assets.robots.g1_23 import G1_23DOF_DOF_ORDER
from z_lab.tasks.ssr.config.g1_23.ssr_env_cfg import UnitreeG123SSREnvCfg


def test_registered_g1_layout():
    cfg = load_cfg_from_registry("ZLab-SSR-Unitree-G1-23DOF", "env_cfg_entry_point")
    assert isinstance(cfg, UnitreeG123SSREnvCfg)
    cfg.sim.physics = cfg.sim.physics.newton_mjwarp
    cfg.validate()
    joints = G1_23DOF_DOF_ORDER
    order = joints[6:12] + joints[:6] + joints[12:13] + joints[18:] + joints[13:18]
    assert cfg.actions.joint_position.joint_names == order
    assert cfg.actions.joint_position.preserve_order
    obs = cfg.observations
    for group in (obs.policy, obs.critic_task, obs.critic_style, obs.foothold):
        assert group.joint_pos_rel.params["asset_cfg"].joint_names == order
    for term in (
        obs.critic_foothold.feet_height_map,
        obs.foothold.feet_height_map,
        obs.feet_support_deficiency.feet_support_deficiency,
        obs.foothold_label.feet_pos_w,
    ):
        assert term.params["asset_cfg"].body_names == ["right_ankle_roll_link", "left_ankle_roll_link"]
        assert term.params["offset"] == cfg.sole_offset


def test_g1_camera_mount_and_visible_meshes():
    cfg = UnitreeG123SSREnvCfg()
    camera = cfg.scene.depth_camera
    assert camera.prim_path == "{ENV_REGEX_NS}/Robot/torso_link"
    assert camera.offset.pos == (0.0576235, 0.01753, 0.42987)
    assert camera.offset.rot == (0.0, 0.40354529635, 0.0, 0.91495966785)
    assert camera.offset.convention == "world" and camera.update_mesh_ids
    assert camera.mesh_prim_paths[0] == cfg.scene.terrain.prim_path
    assert [target.prim_expr for target in camera.mesh_prim_paths[1:]] == [
        "{ENV_REGEX_NS}/Robot/(?!torso_link/)[^/]+/visuals",
        "{ENV_REGEX_NS}/Robot/torso_link/visuals/torso_link_23dof_rev_1_0",
        "{ENV_REGEX_NS}/Robot/torso_link/visuals/logo_link",
    ]


def test_playback_preserves_training_columns_and_settings():
    cfg = UnitreeG123SSREnvCfg()
    cfg.play_mode()
    assert cfg.curriculum.terrain_levels is None
    assert cfg.events.push_robot is None and cfg.events.depth_camera is None
    assert not cfg.observations.depth.enable_corruption and not cfg.observations.policy.enable_corruption
    assert cfg.actions.joint_position.delay_range == (0, 0)
    train = UnitreeG123SSREnvCfg()
    assert cfg.events.reset_base.params.keys() == train.events.reset_base.params.keys()
    assert train.events.push_robot is not None
    assert train.observations.policy.enable_corruption and train.actions.joint_position.delay_range == (0, 2)


def test_height_cache_shares_grids_and_refreshes_only_reset_rows():
    queries = []

    def query(xy):
        queries.append(tuple(xy.shape))
        height = torch.zeros_like(xy[..., 0])
        return height, height.bool().logical_not(), height.bool()

    class Scene(dict):
        terrain = SimpleNamespace(height_map=SimpleNamespace(query=query))

    quat = torch.tensor([0.0, 0.0, 0.0, 1.0])
    data = SimpleNamespace(
        root_link_pos_w=SimpleNamespace(torch=torch.zeros(3, 3)),
        root_link_quat_w=SimpleNamespace(torch=quat.expand(3, 4)),
        body_link_pos_w=SimpleNamespace(torch=torch.zeros(3, 2, 3)),
        body_link_quat_w=SimpleNamespace(torch=quat.expand(3, 2, 4)),
    )
    env = SimpleNamespace(device="cpu", common_step_counter=0, scene=Scene(robot=SimpleNamespace(data=data)))
    obs = UnitreeG123SSREnvCfg().observations
    terms = [
        obs.critic_foothold.base_height_map,
        obs.critic_foothold.feet_height_map,
        obs.foothold.base_height_map,
        obs.foothold.feet_height_map,
        obs.feet_support_deficiency.feet_support_deficiency,
    ]
    for term in terms:
        if term.params["asset_cfg"].body_names:
            term.params["asset_cfg"].body_ids = [1, 0]
    active = [(term.func(term, env), term.params) for term in terms]

    def read():
        return [func(env, **params) for func, params in active]

    terminal = read()
    read()
    full = [(3, 1, 180, 2), (3, 2, 50, 2)]
    assert queries == full
    data.body_link_pos_w.torch[1, 0, 2] = 0.2
    ids = torch.tensor([1])
    for func, _ in active:
        func.reset(ids)
    current = read()
    assert queries == full + [(1, 1, 180, 2), (1, 2, 50, 2)]
    assert not terminal[-1].any()
    torch.testing.assert_close(current[-1], torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(current[1], current[3])
    assert not torch.equal(terminal[1], current[1])
    env.common_step_counter += 1
    queries.clear()
    read()
    assert queries == full
    other = terms[1].copy()
    other.params["offset"] = (0.0, 0.0, 0.1)
    other.func(other, env)(env, **other.params)
    assert queries == full + [full[1]]


def test_native_environment_reset_configuration():
    assert gym.spec("ZLab-SSR-Unitree-G1-23DOF").entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    cfg = UnitreeG123SSREnvCfg()
    assert cfg.compute_final_obs
    reset_terms = [name for name, term in vars(cfg.events).items() if getattr(term, "mode", None) == "reset"]
    refresh = reset_terms.index("refresh_reset_kinematics")
    assert reset_terms.index("reset_base") < refresh
    assert reset_terms.index("reset_robot_joints") < refresh
