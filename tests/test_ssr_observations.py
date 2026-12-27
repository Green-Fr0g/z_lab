"""SSR camera and privileged observation contracts without a physics backend."""

from types import SimpleNamespace

import pytest
import torch

from z_lab.tasks.ssr.ssr_env_cfg import ObservationsCfg, SceneCfg


@pytest.fixture
def camera_env():
    cfg = SceneCfg(num_envs=2, env_spacing=0.0).depth_camera
    shape = (2, cfg.pattern_cfg.height, cfg.pattern_cfg.width, 1)
    depth = torch.linspace(1.0, 2.0, shape[2]).view(1, 1, -1, 1).expand(shape).clone()
    camera = SimpleNamespace(
        cfg=cfg,
        image_shape=shape[1:3],
        frame=torch.zeros(2, dtype=torch.long),
        data=SimpleNamespace(
            output={"distance_to_image_plane": SimpleNamespace(torch=depth)},
            image_mesh_ids=SimpleNamespace(torch=torch.zeros(shape, dtype=torch.int16)),
        ),
    )
    env = SimpleNamespace(
        cfg=SimpleNamespace(observations=ObservationsCfg()), num_envs=2, device="cpu", scene={"depth_camera": camera}
    )
    return env, camera, env.cfg.observations.depth.depth_image


def test_depth_crop_and_range(camera_env):
    env, camera, cfg = camera_env
    raw = camera.data.output["distance_to_image_plane"].torch
    raw[0, 0, 14:19, 0] = torch.tensor([0.05, 4.0, torch.nan, torch.inf, -torch.inf])
    term = cfg.func(cfg, env)
    image = term(env, **cfg.params)
    assert image.shape == (2, 1, 36, 36)
    torch.testing.assert_close(image[1, 0], raw[1, :, 14:50, 0])
    torch.testing.assert_close(image[0, 0, 0, :5], torch.tensor([0.1, 3.0, 3.0, 3.0, 0.1]))
    assert torch.isnan(raw[0, 0, 16, 0])
    cfg.params["crop"] = (0, 0, 14, 13)
    with pytest.raises(ValueError, match="36 x 36"):
        cfg.func(cfg, env)


def test_depth_noise_tracks_robot_mesh_and_camera_frame(camera_env):
    env, camera, cfg = camera_env
    raw = camera.data.output["distance_to_image_plane"].torch
    camera.data.image_mesh_ids.torch[:, :18] = 2
    raw[:, 0] = camera.cfg.max_distance
    term = cfg.func(cfg, env)
    first = term(env, **cfg.params)
    delta = first[:, 0] - raw[:, :, 14:50, 0]
    assert not delta[:, 18:].any() and not delta[:, 0].any()
    assert delta[:, 1:18].std().item() == pytest.approx(0.1, abs=0.015)
    torch.testing.assert_close(term(env, **cfg.params), first)
    camera.frame[0] += 1
    second = term(env, **cfg.params)
    assert not torch.equal(first[0], second[0])
    torch.testing.assert_close(first[1], second[1])
    term.reset([1])
    third = term(env, **cfg.params)
    torch.testing.assert_close(second[0], third[0])
    assert not torch.equal(second[1], third[1])


def test_clean_depth_needs_no_mesh_ids(camera_env):
    env, camera, cfg = camera_env
    camera.cfg.update_mesh_ids = False
    camera.data.image_mesh_ids = None
    with pytest.raises(ValueError, match="update_mesh_ids"):
        cfg.func(cfg, env)
    env.cfg.observations.depth.enable_corruption = False
    term = cfg.func(cfg, env)
    torch.testing.assert_close(
        term(env, **cfg.params)[:, 0], camera.data.output["distance_to_image_plane"].torch[:, :, 14:50, 0]
    )


def test_observation_order_and_clean_critic():
    cfg = ObservationsCfg()
    assert cfg.policy.enable_corruption and cfg.policy.history_length == 5
    for group in (cfg.critic_task, cfg.critic_style, cfg.critic_foothold):
        assert group.concatenate_terms and not group.enable_corruption and group.history_length == 0
    for group in (cfg.policy, cfg.critic_task, cfg.foothold):
        assert group.joint_pos_rel.params["asset_cfg"].preserve_order
        assert group.joint_vel_rel.params["asset_cfg"].preserve_order
    for term in (
        cfg.foothold.feet_pos,
        cfg.foothold.feet_lin_vel,
        cfg.critic_foothold.feet_height_map,
        cfg.foothold_label.feet_pos_w,
    ):
        assert term.params["asset_cfg"].preserve_order
    for group in (cfg.foothold, cfg.foothold_label):
        assert group.feet_contact.params["sensor_cfg"].preserve_order


def test_foothold_inputs_and_label_layout():
    from isaaclab.managers import ObservationTermCfg

    cfg = ObservationsCfg()
    for group in (cfg.foothold, cfg.foothold_label):
        assert group.concatenate_terms and not group.enable_corruption and not group.history_length
    inputs = [name for name, term in vars(cfg.foothold).items() if isinstance(term, ObservationTermCfg)]
    labels = [name for name, term in vars(cfg.foothold_label).items() if isinstance(term, ObservationTermCfg)]
    assert inputs == [
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos_rel",
        "joint_vel_rel",
        "last_action",
        "base_lin_vel",
        "feet_lin_vel",
        "feet_contact",
        "feet_pos",
        "base_height_map",
        "feet_height_map",
    ]
    assert labels == ["base_pose_w", "feet_pos_w", "feet_contact"]
    assert cfg.foothold.base_height_map.params["shape"] == (18, 10)
    assert cfg.foothold.feet_height_map.params["shape"] == (10, 5)
    groups = {
        "critic_task": ["base_lin_vel", *inputs[:6]],
        "critic_style": ["joint_pos_rel", "body_pos_b", "body_ori_b"],
        "critic_foothold": ["base_height_map", "feet_height_map"],
    }
    assert not hasattr(cfg, "critic")
    for key, expected in groups.items():
        group = getattr(cfg, key)
        terms = {name: term for name, term in vars(group).items() if isinstance(term, ObservationTermCfg)}
        assert list(terms) == expected
        for name, term in terms.items():
            if key == "critic_style" and name == "joint_pos_rel":
                from isaaclab.envs.mdp import joint_pos

                assert term.func is joint_pos
            elif name in inputs:
                assert getattr(cfg.foothold, name).func is term.func
                assert getattr(cfg.foothold, name) is not term


def test_critic_amp_body_poses_in_anchor_frame():
    critic = ObservationsCfg().critic_style
    # The anchor faces world +Y. The second body shares its orientation.
    yaw = [0.0, 0.0, 0.5**0.5, 0.5**0.5]
    data = SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=torch.tensor([[[1.0, 2.0, 0.0], [1.0, 3.0, 0.0], [2.0, 2.0, 0.0]]])),
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([[yaw, yaw, [0.0, 0.0, 0.0, 1.0]]])),
    )
    env = SimpleNamespace(num_envs=1, scene={"robot": SimpleNamespace(data=data)})
    for term in (critic.body_pos_b, critic.body_ori_b):
        assert term.params["body_cfg"].preserve_order
        term.params["anchor_cfg"].body_ids = [0]
        term.params["body_cfg"].body_ids = [2, 1]
    pos = critic.body_pos_b.func(env, **critic.body_pos_b.params)
    ori = critic.body_ori_b.func(env, **critic.body_ori_b.params)
    torch.testing.assert_close(pos, torch.tensor([[0.0, -1.0, 0.0, 1.0, 0.0, 0.0]]))
    torch.testing.assert_close(ori, torch.tensor([[0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]))


def test_yaw_aligned_height_maps():
    def query(xy):
        height = xy[..., 0]
        valid = torch.ones_like(height, dtype=torch.bool)
        valid[..., -1] = False
        return height, valid, None

    class Scene(dict):
        terrain = SimpleNamespace(height_map=SimpleNamespace(query=query))

    cfg = ObservationsCfg()
    data = SimpleNamespace(
        root_link_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 1.0]])),
        root_link_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.5**0.5, 0.5**0.5]])),
        body_link_pos_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.1], [0.1, 0.0, 0.1]]])),
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 2, 4)),
    )
    env = SimpleNamespace(device="cpu", common_step_counter=0, scene=Scene(robot=SimpleNamespace(data=data)))
    base = cfg.critic_foothold.base_height_map
    heights = base.func(base, env)(env, **base.params).view(18, 10)
    torch.testing.assert_close(heights[0], torch.linspace(0.55, 1.45, 10))
    assert heights[-1, -1] == 0
    feet = cfg.critic_foothold.feet_height_map
    feet.params["asset_cfg"].body_names = ["r_foot", "l_foot"]
    feet.params["offset"] = (0.04, 0.0, -0.035)
    feet.params["asset_cfg"].body_ids = [1, 0]
    patches = feet.func(feet, env)(env, **feet.params).view(2, 10, 5)
    torch.testing.assert_close(patches[0, :, 0], torch.linspace(0.0375, -0.1875, 10))
    torch.testing.assert_close(patches[1, :, 0], patches[0, :, 0] + 0.1)
    assert not patches[:, -1, -1].any()


def test_sole_velocity_and_ground_contact_order():
    cfg = ObservationsCfg()
    robot = SimpleNamespace(
        root_link_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]])),
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 2, 4)),
        body_link_lin_vel_w=SimpleNamespace(torch=torch.zeros(1, 2, 3)),
        body_link_ang_vel_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, -2.0]]])),
    )
    forces = SimpleNamespace(
        net_forces_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 10.0], [0.0, 0.0, 50.0]]])),
        force_matrix_w=SimpleNamespace(torch=torch.tensor([[[[0.0, 0.0, 10.0]], [[0.0, 0.0, 0.0]]]])),
    )
    env = SimpleNamespace(
        device="cpu", scene={"robot": SimpleNamespace(data=robot), "contact_forces": SimpleNamespace(data=forces)}
    )
    vel = cfg.foothold.feet_lin_vel
    vel.params["offset"] = (0.04, 0.0, 0.0)
    vel.params["asset_cfg"].body_ids = [1, 0]
    torch.testing.assert_close(vel.func(vel, env)(env, **vel.params), torch.tensor([[0.0, -0.08, 0.0, 0.0, 0.04, 0.0]]))
    for group in (cfg.foothold, cfg.foothold_label):
        term = group.feet_contact
        term.params["sensor_cfg"].body_ids = [1, 0]
        torch.testing.assert_close(term.func(env, **term.params), torch.tensor([[1.0, 0.0]]))
