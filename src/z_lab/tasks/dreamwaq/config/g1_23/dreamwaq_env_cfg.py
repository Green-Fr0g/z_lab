from isaaclab.utils import configclass

from z_lab.assets.robots.g1_23 import (
    G1_23DOF_ACTION_SCALE,
    G1_23DOF_ANCHOR_LINK_NAME,
    G1_23DOF_CFG,
    G1_23DOF_DOF_ORDER,
    G1_23DOF_ROOT_LINK_NAME,
)
from z_lab.tasks.dreamwaq.dreamwaq_env_cfg import DreamWaQEnvCfg


@configclass
class UnitreeG123DreamWaQEnvCfg(DreamWaQEnvCfg):
    root_body_name = G1_23DOF_ROOT_LINK_NAME
    anchor_body_name = G1_23DOF_ANCHOR_LINK_NAME
    foot_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    sole_offset = (0.04, 0.0, -0.035)
    joint_names = G1_23DOF_DOF_ORDER

    # 各关节的姿态标准差 (行走, 跑步)，单位为弧度。
    joint_std = {
        "left_hip_pitch_joint": (0.45, 0.65),
        "left_hip_roll_joint": (0.15, 0.2),
        "left_hip_yaw_joint": (0.15, 0.2),
        "left_knee_joint": (0.55, 0.8),
        "left_ankle_pitch_joint": (0.32, 0.45),
        "left_ankle_roll_joint": (0.1, 0.15),
        "right_hip_pitch_joint": (0.45, 0.65),
        "right_hip_roll_joint": (0.15, 0.2),
        "right_hip_yaw_joint": (0.15, 0.2),
        "right_knee_joint": (0.55, 0.8),
        "right_ankle_pitch_joint": (0.32, 0.45),
        "right_ankle_roll_joint": (0.1, 0.15),
        "waist_yaw_joint": (0.2, 0.3),
        "left_shoulder_pitch_joint": (0.15, 0.5),
        "left_shoulder_roll_joint": (0.15, 0.2),
        "left_shoulder_yaw_joint": (0.1, 0.15),
        "left_elbow_joint": (0.15, 0.35),
        "left_wrist_roll_joint": (0.3, 0.3),
        "right_shoulder_pitch_joint": (0.15, 0.5),
        "right_shoulder_roll_joint": (0.15, 0.2),
        "right_shoulder_yaw_joint": (0.1, 0.15),
        "right_elbow_joint": (0.15, 0.35),
        "right_wrist_roll_joint": (0.3, 0.3),
    }

    def __post_init__(self):
        super().__post_init__()

        # ------------------------------scene------------------------------
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.height_scanner.prim_path = f"{{ENV_REGEX_NS}}/Robot/{self.root_body_name}"
        self.scene.left_foot_scanner.prim_path = f"{{ENV_REGEX_NS}}/Robot/{self.foot_body_names[0]}"
        self.scene.right_foot_scanner.prim_path = f"{{ENV_REGEX_NS}}/Robot/{self.foot_body_names[1]}"
        self.scene.left_foot_scanner.offset.pos = (*self.sole_offset[:2], 1.0)
        self.scene.right_foot_scanner.offset.pos = (*self.sole_offset[:2], 1.0)

        # ------------------------------actions------------------------------
        self.actions.joint_position.joint_names = self.joint_names
        self.actions.joint_position.scale = G1_23DOF_ACTION_SCALE.copy()

        # ------------------------------observations------------------------------
        self.observations.policy.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel_rel.params["asset_cfg"].joint_names = self.joint_names

        self.observations.critic.foot_air_time.params["sensor_cfg"].body_names = self.foot_body_names
        self.observations.critic.foot_contact.params["sensor_cfg"].body_names = self.foot_body_names
        self.observations.critic.foot_contact_forces.params["sensor_cfg"].body_names = self.foot_body_names

        # ------------------------------events------------------------------
        self.events.add_base_mass.params["asset_cfg"].body_names = [self.root_body_name]

        # ------------------------------rewards------------------------------
        # Velocity tracking
        self.rewards.track_linear_velocity.weight = 1.5
        self.rewards.track_angular_velocity.weight = 1.5

        # Posture and stability
        self.rewards.upright.weight = 1.0
        self.rewards.pose.weight = 1.0
        self.rewards.body_ang_vel.weight = -0.05
        self.rewards.angular_momentum.weight = -0.005

        # Joint motion, limits and action smoothness
        self.rewards.joint_vel.weight = -0.001
        self.rewards.joint_acc.weight = -2.5e-7
        self.rewards.dof_pos_limits.weight = -1.0
        self.rewards.action_smoothness_l2.weight = -0.01

        # Foot motion and landing
        self.rewards.gait.weight = 0.5
        self.rewards.feet_orientation.weight = -1.0
        self.rewards.foot_clearance.weight = -2.0
        self.rewards.foot_swing_height.weight = -0.25
        self.rewards.foot_slip.weight = -0.1
        self.rewards.soft_landing.weight = -1e-4

        # Self-collision
        self.rewards.self_collisions.weight = -1.0

        # ------------------------------reward parameters------------------------------
        self.rewards.upright.params["asset_cfg"].body_names = [self.anchor_body_name]
        self.rewards.body_ang_vel.params["asset_cfg"].body_names = [self.anchor_body_name]

        self.rewards.pose.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.pose.params["joint_std"] = [self.joint_std[name] for name in self.joint_names]

        self.rewards.gait.params["sensor_cfg"].body_names = self.foot_body_names

        self.rewards.feet_orientation.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.feet_orientation.params["sensor_cfg"].body_names = self.foot_body_names

        self.rewards.foot_clearance.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.foot_clearance.params["offset"] = self.sole_offset

        self.rewards.foot_swing_height.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.foot_swing_height.params["offset"] = self.sole_offset
        self.rewards.foot_swing_height.params["sensor_cfg"].body_names = self.foot_body_names

        self.rewards.foot_slip.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.foot_slip.params["sensor_cfg"].body_names = self.foot_body_names
        self.rewards.foot_slip.params["offset"] = self.sole_offset

        self.rewards.soft_landing.params["sensor_cfg"].body_names = self.foot_body_names


@configclass
class UnitreeG123HistoryPPOEnvCfg(UnitreeG123DreamWaQEnvCfg):
    """Expose the same five proprioceptive frames as one chronological vector for PPO."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.flatten_history_dim = True
        self.observations.policy.history_order = "time"
        self.observations.decoder_velocity = None
