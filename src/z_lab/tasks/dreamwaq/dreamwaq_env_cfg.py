"""Manager-based DreamWaQ locomotion on a curriculum of uneven terrain."""

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from z_lab.tasks.dreamwaq import mdp


@configclass
class DreamWaQSceneCfg(InteractiveSceneCfg):
    """Scene shared by all three humanoids."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.4)),
    )

    robot: ArticulationCfg = MISSING

    height_scanner = RayCasterCfg(
        prim_path=MISSING,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.2, 0.8], ordering="yx"),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        debug_vis=False,
    )

    left_foot_scanner = RayCasterCfg(
        prim_path=MISSING,
        spawn=None,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 1.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.03, size=[0.15, 0.09]),
        max_distance=2.2,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        debug_vis=False,
    )
    right_foot_scanner = RayCasterCfg(
        prim_path=MISSING,
        spawn=None,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 1.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.03, size=[0.15, 0.09]),
        max_distance=2.2,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        debug_vis=False,
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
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
class DreamWaQCommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        rel_lateral_envs=0.0,
        rel_turning_envs=0.10,
        heading_command=True,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-0.5, 0.5),
            heading=(-math.pi, math.pi),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.57, 1.57),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class DreamWaQActionsCfg:
    """Apply position targets in the policy joint order of each robot."""

    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=MISSING,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class DreamWaQObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Share noisy frames in chronological order. The last frame is the actor observation."""

        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel_b,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            delay_min_lag=0,
            delay_max_lag=1,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            delay_min_lag=0,
            delay_max_lag=1,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0,
            delay_max_lag=1
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            delay_min_lag=0,
            delay_max_lag=1
        )
        last_action = ObsTerm(
            func=mdp.last_action,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = False

    @configclass
    class DecoderVelocityCfg(ObsGroup):
        """Provide the current uncorrupted body velocity as a training target."""

        base_lin_vel = ObsTerm(
            func=mdp.imu_lin_vel_b,
            params={"offset": (0.0, 0.0, 0.0)},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(
            func=mdp.imu_lin_vel_b,
            params={"offset": (0.0, 0.0, 0.0)},
        )
        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel_b,
            scale=0.2,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
        )

        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )

        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
            scale=0.05,
        )

        last_action = ObsTerm(
            func=mdp.last_action,
        )

        # Privileged foot observations, ordered left then right.
        foot_air_time = ObsTerm(
            func=mdp.FootAirTime,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            },
        )
        foot_contact = ObsTerm(
            func=mdp.foot_contact,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            },
        )
        foot_contact_forces = ObsTerm(
            func=mdp.foot_contact_forces,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            },
        )

        height_scan = ObsTerm(
            func=mdp.terrain_scan,
            params={"sensor_names": ("height_scanner", "left_foot_scanner", "right_foot_scanner")},
            clip=(-1.0, 1.0),
            scale=5.0,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    decoder_velocity: DecoderVelocityCfg = DecoderVelocityCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class DreamWaQEventsCfg:
    # Startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # Reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    # Interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class DreamWaQTerminationsCfg:
    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )
    base_height = DoneTerm(
        func=mdp.low_base,
        params={"sensor_names": ("height_scanner",), "minimum_height": 0.2},
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.7},
    )


@configclass
class DreamWaQCurriculumCfg:
    """地形按行走距离升降级，速度指令独立按控制步扩展。"""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

    # 线性课程
    command_vel = CurrTerm(
        func=mdp.commands_vel_linear,
        params={
            "command_name": "base_velocity",
            "velocity_linear": {
                "start_step": 0,
                "during_steps": 2000 * 24,
            },
        },
    )


@configclass
class DreamWaQRewardsCfg:
    """Locomotion gait rewards with terrain-relative foot heights."""

    # Velocity tracking
    track_linear_velocity = RewTerm(
        func=mdp.track_linear_velocity,
        weight=0.0,
        params={"std": 0.5},
    )
    track_angular_velocity = RewTerm(
        func=mdp.track_angular_velocity,
        weight=0.0,
        params={"std": math.sqrt(1.0)},
    )

    upright = RewTerm(
        func=mdp.upright,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "std": math.sqrt(0.2),
        },
    )

    pose = RewTerm(
        func=mdp.VariablePosture,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "joint_std": MISSING,
            "standing_std": 0.05,
            "walking_threshold": 0.05,
            "running_threshold": 1.5,
        },
    )
    body_ang_vel = RewTerm(
        func=mdp.body_angular_velocity_penalty,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    angular_momentum = RewTerm(
        func=mdp.angular_momentum_penalty,
        weight=0.0,
    )

    # Joint motion, limits and action smoothness
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=0.0,
    )
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=0.0,
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=0.0,
    )
    action_smoothness_l2 = RewTerm(
        func=mdp.ActionSmoothnessL2,
        weight=0.0,
    )

    # Foot motion and landing
    gait = RewTerm(
        func=mdp.feet_gait,
        weight=0.0,
        params={
            "period": 0.8,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    feet_orientation = RewTerm(
        func=mdp.feet_orientation,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=MISSING, preserve_order=True),
            "sensor_names": ("left_foot_scanner", "right_foot_scanner"),
            "min_force": 40.0,
            "max_residual": 0.015,
            "tolerance": math.radians(5.0),
        },
    )
    foot_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "offset": MISSING,
            "sensor_names": ("left_foot_scanner", "right_foot_scanner"),
            "target_height": 0.1,
            "command_threshold": 0.05,
        },
    )
    foot_swing_height = RewTerm(
        func=mdp.FeetSwingHeight,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "offset": MISSING,
            "sensor_names": ("left_foot_scanner", "right_foot_scanner"),
            "target_height": 0.1,
            "command_threshold": 0.05,
        },
    )
    foot_slip = RewTerm(
        func=mdp.feet_slip,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "offset": MISSING,
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            "command_threshold": 0.05,
        },
    )
    soft_landing = RewTerm(
        func=mdp.SoftLanding,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            "command_threshold": 0.05,
        },
    )

    # Self-collision
    self_collisions = RewTerm(
        func=mdp.self_collision_cost,
        weight=0.0,
        params={"force_threshold": 10.0},
    )


@configclass
class DreamWaQEnvCfg(ManagerBasedRLEnvCfg):
    """Shared environment settings; concrete robots provide rewards and scene robot."""

    scene: DreamWaQSceneCfg = DreamWaQSceneCfg(
        num_envs=4096,
        env_spacing=2.5,
    )

    observations: DreamWaQObservationsCfg = DreamWaQObservationsCfg()
    actions: DreamWaQActionsCfg = DreamWaQActionsCfg()
    commands: DreamWaQCommandsCfg = DreamWaQCommandsCfg()

    rewards: DreamWaQRewardsCfg = DreamWaQRewardsCfg()
    terminations: DreamWaQTerminationsCfg = DreamWaQTerminationsCfg()
    events: DreamWaQEventsCfg = DreamWaQEventsCfg()
    curriculum: DreamWaQCurriculumCfg = DreamWaQCurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = mdp.DreamWaQPhysicsCfg()
        self.sim.physics_material = self.scene.terrain.physics_material

        self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain_levels is not None
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.left_foot_scanner.update_period = self.decimation * self.sim.dt
        self.scene.right_foot_scanner.update_period = self.decimation * self.sim.dt

    def play_mode(self):
        super().play_mode()

        # 播放时关闭随机推力事件
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        self.scene.terrain.terrain_generator.curriculum = False
        self.curriculum.terrain_levels = None
        self.curriculum.command_vel = None
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
