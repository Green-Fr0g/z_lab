"""Bind SSR symmetry to the G1 23-DOF task."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ssr.utils import SSRSymmetry

    from isaaclab.envs import ManagerBasedRLEnv


# Signs follow the axes in g1_23dof_rev_1_0_mjlab_feet.usda, including
# the angled hip-roll and paired shoulder-pitch axes.
G1_23_SSR_JOINT_SIGNS = {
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

    return SSRSymmetry.from_env(env).to(env.device)
