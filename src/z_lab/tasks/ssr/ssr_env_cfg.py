"""Shared configuration for SSR humanoid traversal."""

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import bad_orientation, illegal_contact
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCameraCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from z_lab.tasks.amp.amp_env_cfg import AmpObservationsCfg
from z_lab.tasks.locomotion.mdp.physics import SimplePhysicsCfg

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
    # Robot configurations supply the camera mount and visible meshes.
    depth_camera = MultiMeshRayCasterCameraCfg(
        prim_path=MISSING,
        mesh_prim_paths=[
            "/World/ground",  # Mesh 0 is terrain. All remaining meshes belong to the robot.
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/[^/]+/visuals", track_mesh_transforms=True
            ),
        ],
        update_mesh_ids=True,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=MISSING, rot=(0.0, math.sin(math.radians(25)), 0.0, math.cos(math.radians(25))), convention="world"
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            width=64,
            height=36,
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(87) / 2),
            vertical_aperture=2 * math.tan(math.radians(58) / 2),
        ),
        data_types=["distance_to_image_plane"],
        max_distance=3.0,
        depth_clipping_behavior="max",
    )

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

    joint_position = mdp.DelayedJointPositionActionCfg(
        delay_range=(0, 2),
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
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = False

    @configclass
    class DepthCfg(ObsGroup):
        """Single camera frame in metres, shaped (N, 1, 36, 36)."""

        depth_image = ObsTerm(
            func=mdp.DepthImage,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "crop": (0, 0, 14, 14),  # top, bottom, left, right
                "depth_range": (0.1, 3.0),
                "noise_std": 0.1,  # Self-occluded pixels only, Table 10.
            },
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class TaskCriticCfg(ObsGroup):
        """Task critic V_l. Command tracking and robot state."""

        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel
        )
        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel_b
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class StyleCriticCfg(ObsGroup):
        """Motion style critic V_s. Joint positions and AMP poses (one per joint and nine per body)."""
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
        )

        body_pos_b = ObsTerm(
            func=mdp.robot_body_pos_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "body_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
            },
        )
        body_ori_b = ObsTerm(
            func=mdp.robot_body_ori_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "body_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class FootholdCriticCfg(ObsGroup):
        """Foothold guidance critic V_f. Base and sole height maps (180 + 100)."""

        base_height_map = ObsTerm(
            func=mdp.HeightMap,
            params={"asset_cfg": SceneEntityCfg("robot"), "shape": (18, 10), "spacing": 0.1, "offset": (0.0, 0.0, 0.0)},
        )
        feet_height_map = ObsTerm(
            func=mdp.HeightMap,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "shape": (10, 5),
                "spacing": 0.025,
                "offset": MISSING,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class FootholdCfg(ObsGroup):
        """Clean state for foothold prediction. The algorithm appends the current action."""

        # ── Current proprioception ──
        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel_b
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
        )
        last_action = ObsTerm(
            func=mdp.last_action
        )

        # ── Privileged motion and contacts (17) ──
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel
        )
        feet_lin_vel = ObsTerm(
            func=mdp.BodyPoint,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "offset": MISSING,
                "velocity": True,
            },
        )
        feet_contact = ObsTerm(
            func=mdp.foot_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True)},
        )
        feet_pos = ObsTerm(
            func=mdp.BodyPoint,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True), "offset": MISSING},
        )

        # ── Base and sole height maps (180 + 100) ──
        base_height_map = ObsTerm(
            func=mdp.HeightMap,
            params={"asset_cfg": SceneEntityCfg("robot"), "shape": (18, 10), "spacing": 0.1, "offset": (0.0, 0.0, 0.0)},
        )
        feet_height_map = ObsTerm(
            func=mdp.HeightMap,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "shape": (10, 5),
                "spacing": 0.025,
                "offset": MISSING,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class FootholdLabelCfg(ObsGroup):
        """World-frame data for labeling future contacts in the rollout."""

        base_pose_w = ObsTerm(
            func=mdp.base_pose_w
        )
        feet_pos_w = ObsTerm(
            func=mdp.BodyPoint,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "offset": MISSING,
                "world": True,
            },
        )
        feet_contact = ObsTerm(
            func=mdp.foot_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True)},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class FeetSupportDeficiencyCfg(ObsGroup):
        """Current sole support in the same foot order as foothold_label.feet_contact."""

        feet_support_deficiency = ObsTerm(
            func=mdp.FeetSupportDeficiency,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
                "shape": (10, 5),
                "spacing": 0.025,
                "offset": MISSING,
                "height_tolerance": 0.025,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class AmpTerrainCfg(ObsGroup):
        """Keep routing metadata separate from the raw frame consumed by AMPFeature."""

        terrain_column = ObsTerm(func=mdp.terrain_column)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    depth: DepthCfg = DepthCfg()
    critic_task: TaskCriticCfg = TaskCriticCfg()
    critic_style: StyleCriticCfg = StyleCriticCfg()
    critic_foothold: FootholdCriticCfg = FootholdCriticCfg()
    foothold: FootholdCfg = FootholdCfg()
    foothold_label: FootholdLabelCfg = FootholdLabelCfg()
    feet_support_deficiency: FeetSupportDeficiencyCfg = FeetSupportDeficiencyCfg()
    amp: AmpObservationsCfg.AmpCfg = AmpObservationsCfg.AmpCfg()
    amp_terrain: AmpTerrainCfg = AmpTerrainCfg()


@configclass
class EventsCfg:
    """SSR dynamics and depth sensing randomization (Table 10)."""

    # Startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_(roll|x)_link"),
            "static_friction_range": (0.2, 1.25),
            "dynamic_friction_range": (0.2, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis|base_link|body"),
            "mass_distribution_params": (-2.0, 10.0),
            "operation": "add",
        },
    )
    link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!(pelvis|base_link|body)$).*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis|base_link|body"),
            "com_range": {axis: (-0.1, 0.1) for axis in "xyz"},
        },
    )
    link_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!(pelvis|base_link|body)$).*"),
            "com_range": {axis: (-0.01, 0.01) for axis in "xyz"},
        },
    )
    motor_strength = EventTerm(
        func=mdp.RandomizeMotorStrength,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "strength_range": (0.8, 1.2)},
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    depth_camera = EventTerm(
        func=mdp.randomize_depth_camera,
        mode="startup",
        params={
            "sensor_cfg": SceneEntityCfg("depth_camera"),
            "position_range": (-0.01, 0.01),
            "rotation_range": (-math.radians(1), math.radians(1)),
            "fov_range": (-math.radians(1), math.radians(1)),
        },
    )

    # Reset
    reset_base = EventTerm(
        func=mdp.ResetBase,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "yaw_range": (0.0, 0.0),
            "omni_yaw_range": (-math.pi, math.pi),
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )


    # Interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(12.0, 12.0),
        params={"velocity_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4)}},
    )


@configclass
class RewardsCfg:
    """Locomotion reward r_l for critic_task (advantage weight 1.0, Tables 6–7)."""

    # ── Velocity tracking ──
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.8, params={"command_name": "base_velocity", "std": 0.5}
    )

    # ── Base stability ──
    orientation_exp = RewTerm(func=mdp.orientation_exp, weight=0.5, params={"std": 0.1})
    ang_vel_xy_exp = RewTerm(func=mdp.ang_vel_xy_exp, weight=0.25, params={"std": 0.5})
    base_height_exp = RewTerm(func=mdp.base_height_exp, weight=0.4, params={"target_height": 0.68, "std": 0.1})

    # ── Action smoothness ──
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.12)
    action_smoothness_l2 = RewTerm(func=mdp.ActionSmoothness, weight=-0.06)

    # ── Joint regularization (controlled joints only) ──
    joint_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.96,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
    )
    joint_torque_l2 = RewTerm(
        func=mdp.joint_torque_l2,
        weight=-0.6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
    )
    joint_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.8,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
    )
    joint_vel_limits = RewTerm(
        func=mdp.joint_vel_limits,
        weight=-6.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
    )
    joint_torque_limits = RewTerm(
        func=mdp.joint_torque_limits,
        weight=-6.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True)},
    )
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-0.12,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=MISSING, preserve_order=True),
            "command_name": "base_velocity",
            "command_threshold": 0.15,
        },
    )

    # ── Gait and contact ──
    single_support = RewTerm(
        func=mdp.SingleSupport,
        weight=0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True),
            "command_name": "base_velocity",
            "command_threshold": 0.15,
            "support_window": 0.2,
        },
    )
    feet_impact_velocity = RewTerm(
        func=mdp.FeetContactVelocity,
        weight=-1.3,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True),
            "offset": MISSING,
            "vertical": True,
        },
    )
    feet_slip = RewTerm(
        func=mdp.FeetContactVelocity,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True),
            "offset": MISSING,
            "vertical": False,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True),
            "target_air_time": 0.4,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True),
            "stumble_ratio": 3.0,
        },
    )
    feet_lateral_distance_exp = RewTerm(
        func=mdp.FeetLateralDistance,
        weight=0.08,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
            "offset": MISSING,
            "min_distance": 0.22,
            "std": math.sqrt(0.03),  # Table 6 uses a linear shortfall divided by std**2.
        },
    )

    # ── Algorithm-side rewards (excluded from the environment reward sum) ──
    # critic_foothold: imagined_foothold_guidance, term weight 1.0, advantage weight 0.25.
    # r_f = exp(-sum(rho_tilde_i)**2 / std**2), std = 0.25. Continuous slopes have zero deficiency.
    # critic_style: AMP, term weight 1.0, advantage weight 0.2.
    # r_s = max(0, 1 - 0.25 * (D_i(psi_t) - 1)**2), using the terrain-specific discriminator.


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


@configclass
class SSREnvCfg(ManagerBasedRLEnvCfg):
    """Shared SSR environment. Robot configurations supply the asset, camera mount and body selections."""

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.compute_final_obs = True
        self.decimation = 4
        self.episode_length_s = 20.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = SimplePhysicsCfg()
        self.sim.physics_material = self.scene.terrain.physics_material

        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.depth_camera.update_period = self.sim.dt * self.decimation

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = min(self.scene.num_envs, self.scene.terrain.terrain_generator.num_cols)
        self.actions.joint_position.delay_range = (0, 0)
        self.curriculum.terrain_levels = None
        self.events.push_robot = None
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.link_mass = None
        self.events.base_com = None
        self.events.link_com = None
        self.events.motor_strength = None
        self.events.actuator_gains = None
        self.events.depth_camera = None
