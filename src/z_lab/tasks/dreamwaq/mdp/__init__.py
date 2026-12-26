"""DreamWaQ terrain-aware terms and shared locomotion terms."""

from isaaclab.envs.mdp import *  # noqa: F401,F403

from isaaclab_tasks.core.velocity.mdp import terrain_levels_vel  # noqa: F401

from z_lab.tasks.locomotion.mdp import (  # noqa: F401
    FootAirTime,
    SoftLanding,
    UniformLevelVelocityCommandCfg,
    VariablePosture,
    angular_momentum_penalty,
    body_angular_velocity_penalty,
    commands_vel_linear,
    feet_slip,
    foot_contact,
    foot_contact_forces,
    imu_ang_vel_b,
    imu_lin_vel_b,
    self_collision_cost,
    track_angular_velocity,
    track_linear_velocity,
    upright,
)

from .observations import terrain_scan  # noqa: F401
from .physics import DreamWaQPhysicsCfg  # noqa: F401
from .rewards import ActionSmoothnessL2, FeetSwingHeight, feet_clearance, feet_gait, feet_orientation  # noqa: F401
from .terminations import low_base  # noqa: F401
