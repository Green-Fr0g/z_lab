"""Shared configuration for SSR humanoid traversal."""

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs.mdp import JointPositionActionCfg, bad_orientation, illegal_contact
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp
from .terrains import SSR_TERRAINS_CFG, SSRTerrainImporter


@configclass
class SceneCfg(InteractiveSceneCfg):
    """SSR terrain and contact sensing with a robot-specific depth camera."""

    terrain = TerrainImporterCfg(
        class_type=SSRTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=SSR_TERRAINS_CFG,
        # Start below the mean terrain level that enables imagined foothold guidance.
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.48, 0.55, 0.62)),
    )

    robot: ArticulationCfg = MISSING
    depth_camera: MultiMeshRayCasterCameraCfg = MISSING

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=4,
        track_air_time=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAACLAB_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class ActionsCfg:
    """Apply scaled offsets from the default pose in each robot's policy joint order."""

    joint_position = JointPositionActionCfg(
        asset_name="robot",
        joint_names=MISSING,
        scale=MISSING,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class CommandsCfg:
    """Paper-based traversal and omnidirectional velocity command configuration."""

    base_velocity = mdp.SSRVelocityCommandCfg(
        class_type=mdp.SSRVelocityCommand,
        asset_name="robot",
        # Sample once at reset. Traversal progress assumes a fixed world speed.
        resampling_time_range=(10e6, 10e6),
        rel_standing_envs=0.02,
        heading_ang_vel_limit=(-1.2, 1.2),
        heading_control_stiffness=1.0,
        terrain_ranges={
            "flat": mdp.TerrainVelocityRangeCfg(
                lin_vel_x=(-1.0, 1.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-1.2, 1.2),
            ),
            "rough": mdp.TerrainVelocityRangeCfg(
                lin_vel_x=(-1.0, 1.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-1.2, 1.2),
            ),
            "slope_up": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(-1.0, 1.0),
                heading=(-math.radians(80.0), math.radians(80.0)),
            ),
            "slope_down": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(-1.0, 1.0),
                heading=(-math.radians(80.0), math.radians(80.0)),
            ),
            "stairs_up": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(0.0, 1.2),
                heading=(-math.radians(30.0), math.radians(30.0)),
            ),
            "stairs_down": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(0.0, 1.2),
                heading=(-math.radians(30.0), math.radians(30.0)),
            ),
            "discrete": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(0.0, 1.2),
                heading=(-math.radians(30.0), math.radians(30.0)),
            ),
            "gap": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(0.0, 1.2),
                heading=(-math.radians(15.0), math.radians(15.0)),
            ),
            "platform_up": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(0.0, 1.2),
                heading=(-math.radians(15.0), math.radians(15.0)),
            ),
            "platform_down": mdp.TerrainVelocityRangeCfg(
                forward_velocity=(0.0, 1.2),
                heading=(-math.radians(15.0), math.radians(15.0)),
            ),
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Chronological proprioception history in Table 12 order, with the current frame last."""

        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel_b,
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        # Robot configurations supply the same ordered joints as ActionsCfg.joint_position.
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Episode boundaries for SSR traversal.

    Ordering matters: Isaac Lab evaluates terms in definition order and suppresses
    value-bootstrapping only for the first ``terminated`` flag it sees, so hard
    failures must come before soft truncations.
    """

    # ── hard failures (terminated=True, no bootstrap) ────────────────────────
    bad_orientation = DoneTerm(
        func=bad_orientation,
        params={"limit_angle": 0.7},
    )
    base_contact = DoneTerm(
        func=illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis|torso_link|base_link|body"),
            "threshold": 1.0,
        },
    )
    foot_in_gap = DoneTerm(
        func=mdp.FootInGap,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_(roll|x)_link"), "depth": 0.1},
    )
    outside_obstacle = DoneTerm(
        func=mdp.outside_tile,
        params={"command_name": "base_velocity", "omni": False},
    )

    # ── soft truncations (time_out=True, value bootstrap applied) ────────────
    outside_omni = DoneTerm(
        func=mdp.outside_tile,
        params={"command_name": "base_velocity", "omni": True},
        time_out=True,
    )
    terrain_complete = DoneTerm(
        func=mdp.terrain_complete,
        params={"command_name": "base_velocity", "finish_margin": 1.0},
        time_out=True,
    )
    time_out = DoneTerm(func=mdp.episode_timeout, time_out=True)


@configclass
class CurriculumCfg:
    """Adjust obstacle difficulty only at episode boundaries."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_ssr,
        params={"command_name": "base_velocity", "min_command_distance": 1.0, "move_down_ratio": 0.5},
    )
