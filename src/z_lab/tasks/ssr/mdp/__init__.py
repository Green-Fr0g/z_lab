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
    track_ang_vel_z_exp,
)

from z_lab.tasks.amp.mdp.observations import robot_body_ori_b, robot_body_pos_b
from z_lab.tasks.locomotion.mdp.observations import foot_contact, imu_ang_vel_b

from .actions import DelayedJointPositionActionCfg
from .commands import SSRVelocityCommand, SSRVelocityCommandCfg, TerrainVelocityRangeCfg
from .curriculums import terrain_levels_ssr
from .events import RandomizeMotorStrength, ResetBase, randomize_depth_camera, refresh_reset_kinematics
from .observations import (
    BodyPoint,
    DepthImage,
    FeetSupportDeficiency,
    HeightMap,
    base_lin_vel,
    base_pose_w,
    terrain_column,
)
from .rewards import (
    ActionSmoothness,
    FeetContactVelocity,
    FeetLateralDistance,
    SingleSupport,
    action_rate_l2,
    ang_vel_xy_exp,
    base_height_exp,
    feet_air_time,
    feet_stumble,
    joint_deviation_l1,
    joint_pos_limits,
    joint_torque_l2,
    joint_torque_limits,
    joint_vel_l2,
    joint_vel_limits,
    orientation_exp,
    stand_still,
    track_lin_vel_xy_exp,
)
from .terminations import FootInGap, episode_timeout, outside_tile, terrain_complete
