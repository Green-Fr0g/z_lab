"""Unit tests for Mimic MDP helpers and task configurations."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

from isaaclab_tasks.utils import load_cfg_from_registry

import z_lab.tasks  # noqa: F401
from z_lab.tasks.mimic.mdp.commands import MotionCommand, MotionLoader
from z_lab.tasks.mimic.mdp.rewards import _get_body_indexes, self_collision_cost


def _write_motion(path, *, body_names=("pelvis", "torso_link", "hand"), root_link_name="pelvis"):
    num_frames, num_bodies, num_joints = 3, len(body_names), 2
    body_positions = np.arange(num_frames * num_bodies * 3, dtype=np.float32).reshape(num_frames, num_bodies, 3)
    np.savez(
        path,
        fps=np.array([50.0]),
        root_link_name=np.array([root_link_name]),
        body_names=np.array(body_names),
        dof_names=np.array(["joint_a", "joint_b"]),
        dof_positions=np.zeros((num_frames, num_joints), dtype=np.float32),
        dof_velocities=np.zeros((num_frames, num_joints), dtype=np.float32),
        body_positions=body_positions,
        body_rotations=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_frames, num_bodies, 1)),
        body_linear_velocities=np.zeros((num_frames, num_bodies, 3), dtype=np.float32),
        body_angular_velocities=np.zeros((num_frames, num_bodies, 3), dtype=np.float32),
    )


def test_motion_loader_selects_requested_bodies_in_order(tmp_path):
    motion_file = tmp_path / "motion.npz"
    _write_motion(motion_file)

    loader = MotionLoader(str(motion_file), body_names=["pelvis", "hand", "torso_link"])

    expected = torch.arange(3 * 3 * 3, dtype=torch.float32).reshape(3, 3, 3)[:, [0, 2, 1]]
    assert torch.equal(loader.body_pos_w, expected)
    assert loader.root_link_name == "pelvis"


def test_motion_loader_rejects_body_names_not_in_file(tmp_path):
    motion_file = tmp_path / "motion.npz"
    _write_motion(motion_file)

    with pytest.raises(ValueError, match="were not found"):
        MotionLoader(str(motion_file), body_names=["pelvis", "missing_body"])


def test_motion_loader_locates_root_link_by_name(tmp_path):
    motion_file = tmp_path / "motion.npz"
    _write_motion(motion_file)

    loader = MotionLoader(str(motion_file), body_names=["torso_link", "pelvis"])

    assert loader.root_body_index == 1
    assert loader.body_pos_w[:, 0].equal(torch.arange(3 * 3 * 3, dtype=torch.float32).reshape(3, 3, 3)[:, 1])


def test_motion_loader_rejects_root_link_not_requested(tmp_path):
    motion_file = tmp_path / "motion.npz"
    _write_motion(motion_file)

    with pytest.raises(ValueError, match="root link"):
        MotionLoader(str(motion_file), body_names=["torso_link", "hand"])


def test_aligned_body_poses_rotates_translation_and_orientation_by_yaw():
    motion_anchor_pos = torch.tensor([[0.0, 0.0, 1.0]])
    motion_anchor_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    motion_body_pos = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 1.5]]])
    motion_body_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]])
    robot_anchor_pos = torch.tensor([[2.0, 3.0, 0.8]])
    robot_anchor_quat = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([torch.pi / 2]))
    command = SimpleNamespace(
        cfg=SimpleNamespace(body_names=["anchor", "hand"]),
        anchor_pos_w=motion_anchor_pos,
        anchor_quat_w=motion_anchor_quat,
        robot_anchor_pos_w=robot_anchor_pos,
        robot_anchor_quat_w=robot_anchor_quat,
        body_pos_w=motion_body_pos,
        body_quat_w=motion_body_quat,
    )

    pos_w, quat_w = MotionCommand.aligned_body_poses(command)

    assert torch.allclose(pos_w[0, 0], torch.tensor([2.0, 3.0, 1.0]))
    assert torch.allclose(pos_w[0, 1], torch.tensor([2.0, 4.0, 1.5]))
    expected_quat = quat_mul(robot_anchor_quat[:, None, :].expand(-1, 2, -1), motion_body_quat)
    assert torch.allclose(quat_w, expected_quat)
    assert torch.allclose(
        quat_apply(quat_w[0, 1:2], torch.tensor([[1.0, 0.0, 0.0]])),
        torch.tensor([[0.0, 1.0, 0.0]]),
        atol=1e-6,
    )


def test_get_body_indexes_validates_names():
    command = SimpleNamespace(cfg=SimpleNamespace(body_names=["pelvis", "hand", "ankle"]))
    assert _get_body_indexes(command, None) == [0, 1, 2]
    assert _get_body_indexes(command, ["ankle", "pelvis"]) == [0, 2]

    with pytest.raises(ValueError, match="not tracked"):
        _get_body_indexes(command, ["unknown"])


def _contact_env(internal_forces: torch.Tensor):
    total_forces = internal_forces.sum(dim=3)
    sensor = SimpleNamespace(
        data=SimpleNamespace(
            net_forces_w_history=SimpleNamespace(torch=total_forces),
            force_matrix_w_history=SimpleNamespace(torch=internal_forces),
        )
    )
    return SimpleNamespace(
        cfg=SimpleNamespace(decimation=internal_forces.shape[1]),
        scene=SimpleNamespace(sensors={"contact_forces": sensor}),
    )


def test_self_collision_cost_counts_history_steps_with_robot_contact():
    internal = torch.zeros(2, 4, 2, 1, 3)
    internal[0, 1, 0, 0, 2] = 15.0
    internal[1, 0, 1, 0, 2] = 20.0
    internal[1, 2, 1, 0, 2] = 20.0
    env = _contact_env(internal)

    torch.testing.assert_close(self_collision_cost(env, force_threshold=10.0), torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize("sampling_mode", ["adaptive", "uniform", "start"])
def test_mimic_samplers_set_time_steps_and_metrics(sampling_mode):
    command = SimpleNamespace(
        time_steps=torch.full((4,), 99, dtype=torch.long),
        motion=SimpleNamespace(time_step_total=10),
        metrics={
            "sampling_entropy": torch.zeros(4),
            "sampling_top1_prob": torch.zeros(4),
            "sampling_top1_bin": torch.zeros(4),
        },
        bin_count=4,
        device="cpu",
    )
    env_ids = torch.tensor([1, 3])

    if sampling_mode == "start":
        MotionCommand._start_sampling(command, env_ids)
        assert command.time_steps.tolist() == [99, 0, 99, 0]
        assert torch.all(command.metrics["sampling_entropy"] == 0.0)
    elif sampling_mode == "uniform":
        MotionCommand._uniform_sampling(command, env_ids)
        assert command.time_steps[0] == 99 and command.time_steps[2] == 99
        assert ((command.time_steps[env_ids] >= 0) & (command.time_steps[env_ids] < 10)).all()
        assert torch.all(command.metrics["sampling_entropy"] == 1.0)
        assert torch.allclose(command.metrics["sampling_top1_prob"], torch.full((4,), 0.25))


@pytest.mark.parametrize(
    "task_id",
    [
        "ZLab-Mimic-Unitree-G1",
        "ZLab-Mimic-Unitree-G1-23DOF",
        "ZLab-Mimic-DR02",
        "ZLab-Mimic-Unitree-G1-Wo-State-Estimation",
        "ZLab-Mimic-Unitree-G1-23DOF-Wo-State-Estimation",
        "ZLab-Mimic-DR02-Wo-State-Estimation",
    ],
)
def test_mimic_config_uses_full_step_contacts_and_policy_joint_limits(task_id):
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")

    assert cfg.scene.contact_forces.history_length == cfg.decimation
    assert cfg.scene.contact_forces.filter_prim_paths_expr == ["{ENV_REGEX_NS}/Robot/.*"]
    assert cfg.terminations.ee_body_pos.params["body_names"] is not None
    assert len(cfg.terminations.ee_body_pos.params["body_names"]) == 4
    assert cfg.rewards.joint_limit.params["asset_cfg"].joint_names == cfg.actions.joint_pos.joint_names
    assert cfg.rewards.motion_body_pos.weight == 1.0
    assert not hasattr(cfg.rewards, "undesired_contacts")
    assert cfg.rewards.self_collisions.func is self_collision_cost
    assert cfg.rewards.self_collisions.weight == -1.0


def test_mimic_play_mode_uses_start_sampling():
    cfg = load_cfg_from_registry("ZLab-Mimic-Unitree-G1", "env_cfg_entry_point")
    assert cfg.commands.motion.sampling_mode == "adaptive"

    cfg.play_mode()

    assert cfg.commands.motion.sampling_mode == "start"
    assert cfg.commands.motion.pose_range == {}
    assert cfg.commands.motion.velocity_range == {}
    assert cfg.commands.motion.joint_position_range == (0.0, 0.0)
    assert cfg.scene.num_envs == 4
