"""MDP terms used by the SSR task."""

from isaaclab.envs.mdp import (
    generated_commands,
    joint_pos,
    joint_pos_rel,
    joint_vel_rel,
    last_action,
    projected_gravity,
    push_by_setting_velocity,
    randomize_actuator_gains,
    randomize_rigid_body_com,
    randomize_rigid_body_mass,
    randomize_rigid_body_material,
    reset_joints_by_scale,
)

from z_lab.tasks.amp.mdp.observations import robot_body_ori_b, robot_body_pos_b
from z_lab.tasks.locomotion.mdp.observations import foot_contact, imu_ang_vel_b

from .actions import DelayedJointPositionActionCfg
from .commands import SSRVelocityCommand, SSRVelocityCommandCfg, TerrainVelocityRangeCfg
from .curriculums import terrain_levels_ssr
from .events import RandomizeMotorStrength, ResetBase, randomize_depth_camera
from .observations import BodyPoint, DepthImage, HeightMap, base_lin_vel, base_pose_w
from .terminations import FootInGap, episode_timeout, outside_tile, terrain_complete
