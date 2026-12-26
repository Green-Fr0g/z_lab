"""MDP terms used by the SSR task."""

from isaaclab.envs.mdp import generated_commands, joint_pos_rel, joint_vel_rel, last_action, projected_gravity

from z_lab.tasks.locomotion.mdp.observations import imu_ang_vel_b

from .commands import SSRVelocityCommand, SSRVelocityCommandCfg, TerrainVelocityRangeCfg
from .curriculums import terrain_levels_ssr
from .terminations import FootInGap, outside_tile, terrain_complete
