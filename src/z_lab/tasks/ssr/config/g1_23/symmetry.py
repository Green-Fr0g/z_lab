"""Bind SSR symmetry to the G1 23-DOF task."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ssr.utils import SSRSymmetry

    from isaaclab.envs import ManagerBasedRLEnv


# Signs follow the axes in g1_23dof_rev_1_0_mjlab_feet.usda, including
# the angled hip-roll and paired shoulder-pitch axes.
_JOINT_SIGNS = {
    "left_hip_pitch_joint": 1,
    "left_hip_roll_joint": -1,
    "left_hip_yaw_joint": -1,
    "left_knee_joint": 1,
    "left_ankle_pitch_joint": 1,
    "left_ankle_roll_joint": -1,
    "right_hip_pitch_joint": 1,
    "right_hip_roll_joint": -1,
    "right_hip_yaw_joint": -1,
    "right_knee_joint": 1,
    "right_ankle_pitch_joint": 1,
    "right_ankle_roll_joint": -1,
    "waist_yaw_joint": -1,
    "left_shoulder_pitch_joint": 1,
    "left_shoulder_roll_joint": -1,
    "left_shoulder_yaw_joint": -1,
    "left_elbow_joint": 1,
    "left_wrist_roll_joint": -1,
    "right_shoulder_pitch_joint": 1,
    "right_shoulder_roll_joint": -1,
    "right_shoulder_yaw_joint": -1,
    "right_elbow_joint": 1,
    "right_wrist_roll_joint": -1,
}


def build_symmetry(env: ManagerBasedRLEnv) -> SSRSymmetry:
    """Build the G1 mirror mapping using the running SSR environment's configured order."""
    from ssr.utils import SSRSymmetry

    cfg = env.cfg
    joint_names = cfg.actions.joint_position.joint_names
    style_body_names = cfg.observations.critic_style.body_pos_b.params["body_cfg"].body_names
    foothold = cfg.observations.critic_foothold
    return SSRSymmetry(
        joint_names,
        _JOINT_SIGNS,
        style_body_names,
        foothold.feet_height_map.params["asset_cfg"].body_names,
        foothold.base_height_map.params["shape"],
        foothold.feet_height_map.params["shape"],
        env.observation_manager.active_terms,
    ).to(env.device)
