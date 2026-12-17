"""Shared velocity-tracking locomotion configuration for flat terrain."""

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
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from z_lab.tasks.locomotion import mdp


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Scene shared by all three humanoids."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = MISSING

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
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        rel_lateral_envs=0.10,
        rel_turning_envs=0.10,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-0.5, 0.5),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 3.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-0.7, 0.7),
        ),
    )


@configclass
class ActionsCfg:
    """Apply position targets in the policy joint order of each robot."""

    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel_b,
            scale=0.2,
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

        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )

        last_action = ObsTerm(
            func=mdp.last_action,
        )

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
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
        foot_height = ObsTerm(
            func=mdp.foot_height,
            params={
                "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
                "offset": MISSING,
            },
        )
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

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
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
class TerminationsCfg:
    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )
    base_height = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.2},
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.7},
    )


@configclass
class CurriculumCfg:
    """三种速度课程只启用一种，切换时将另外两段注释掉。"""

    # 线性课程
    command_vel = CurrTerm(
        func=mdp.commands_vel_linear,
        params={
            "command_name": "base_velocity",
            "velocity_linear": {
                "start_step": 0,
                "during_steps": 5000 * 24,
            },
        },
    )

    # 阶梯课程
    # command_vel = CurrTerm(
    #     func=mdp.commands_vel_step,
    #     params={
    #         "command_name": "base_velocity",
    #         "velocity_stages": [
    #             {
    #                 "step": 0,
    #                 "lin_vel_x": (-1.0, 1.0),
    #                 "lin_vel_y": (-1.0, 1.0),
    #                 "ang_vel_z": (-0.5, 0.5),
    #             },
    #             {
    #                 "step": 2500 * 24,
    #                 "lin_vel_x": (-1.5, 2.0),
    #                 "lin_vel_y": (-1.0, 1.0),
    #                 "ang_vel_z": (-0.6, 0.6),
    #             },
    #             {
    #                 "step": 5000 * 24,
    #                 "lin_vel_x": (-2.0, 3.0),
    #                 "lin_vel_y": (-1.0, 1.0),
    #                 "ang_vel_z": (-0.7, 0.7),
    #             },
    #         ],
    #     },
    # )

    # 奖励课程
    # command_vel = CurrTerm(
    #     func=mdp.commands_vel_reward,
    #     params={
    #         "command_name": "base_velocity",
    #         "velocity_reward": {
    #             "threshold_ratio": 0.8,
    #             "delta": 0.1,
    #             "update_interval_steps": 50 * 24,
    #         },
    #     },
    # )


@configclass
class RewardsCfg:
    """Z-MJ flat velocity rewards shared across humanoids."""

    # Velocity tracking
    track_linear_velocity = RewTerm(
        func=mdp.track_linear_velocity,
        weight=0.0,
        params={"std": 0.5},
    )
    track_angular_velocity = RewTerm(
        func=mdp.track_angular_velocity,
        weight=0.0,
        params={"std": math.sqrt(0.5)},
    )

    # Posture and stability
    # base_height = RewTerm(
    #     func=mdp.base_height_l2,
    #     weight=0.0,
    #     params={"target_height": 0.78},  # G1 and G1 23-DOF
    # )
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
            "joint_std": MISSING,  # 各机型按策略关节顺序填写行走和跑步标准差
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
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2,
        weight=0.0,
    )

    # Foot motion and landing
    # gait = RewTerm(
    #     func=mdp.feet_gait,
    #     weight=0.0,
    #     params={
    #         "period": 0.8,
    #         "offset": [0.0, 0.5],
    #         "threshold": 0.55,
    #         "command_name": "base_velocity",
    #         "sensor_cfg": SceneEntityCfg(
    #             "contact_forces",
    #             body_names=["left_ankle_(roll|x)_link", "right_ankle_(roll|x)_link"],
    #             preserve_order=True,
    #         ),
    #     },
    # )
    foot_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "offset": MISSING,
            "target_height": 0.1,
            "command_threshold": 0.05,
        },
    )
    foot_swing_height = RewTerm(
        func=mdp.FeetSwingHeight,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "offset": MISSING,
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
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
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """Shared environment settings; concrete robots provide rewards and scene robot."""

    scene: RobotSceneCfg = RobotSceneCfg(
        num_envs=4096,
        env_spacing=2.5,
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()

    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = mdp.SimplePhysicsCfg()
        self.sim.physics_material = self.scene.terrain.physics_material

        self.scene.contact_forces.update_period = self.sim.dt

    def play_mode(self):
        super().play_mode()

        # 播放时关闭随机推力事件
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        self.curriculum.command_vel = None
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
