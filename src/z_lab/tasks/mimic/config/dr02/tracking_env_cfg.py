"""DR02 motion-mimic environment configuration."""

from pathlib import Path

from isaaclab.utils import configclass

from z_lab.assets import Z_LAB_ASSETS_DIR
from z_lab.assets.robots.dr02 import (
    DR02_ACTION_SCALE,
    DR02_ANCHOR_LINK_NAME,
    DR02_CFG,
    DR02_DOF_ORDER,
    DR02_IMU_OFFSET,
    DR02_MIMIC_LINK_NAMES,
)
from z_lab.tasks.mimic.tracking_env_cfg import TrackingEnvCfg

MOTION_FILE = Path(__file__).resolve().parent / "motion" / "dance.npz"
if not MOTION_FILE.is_file():
    MOTION_FILE = Z_LAB_ASSETS_DIR / "motions" / "motion_tracking" / "dr02" / "dance.npz"


@configclass
class DR02MimicEnvCfg(TrackingEnvCfg):
    """DR02 motion-mimic task."""

    anchor_body_name = DR02_ANCHOR_LINK_NAME
    body_names = DR02_MIMIC_LINK_NAMES
    limb_end_body_names = [
        "left_ankle_x_link",
        "right_ankle_x_link",
        "left_wrist_y_link",
        "right_wrist_y_link",
    ]
    joint_names = DR02_DOF_ORDER
    action_scale = DR02_ACTION_SCALE

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = DR02_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.joint_names = self.joint_names
        self.actions.joint_pos.scale = self.action_scale
        self.commands.motion.motion_file = str(MOTION_FILE)
        self.commands.motion.anchor_body_name = self.anchor_body_name
        self.commands.motion.body_names = self.body_names
        self.commands.motion.joint_names = self.joint_names
        self.events.add_joint_default_pos.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_limit.params["asset_cfg"].joint_names = self.joint_names

        self.observations.policy.base_lin_vel.params["offset"] = DR02_IMU_OFFSET
        self.observations.critic.base_lin_vel.params["offset"] = DR02_IMU_OFFSET
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        self.rewards.motion_global_anchor_pos.weight = 0.5
        self.rewards.motion_global_anchor_ori.weight = 0.5
        self.rewards.motion_body_pos.weight = 1.0
        self.rewards.motion_body_ori.weight = 1.0
        self.rewards.motion_body_lin_vel.weight = 1.0
        self.rewards.motion_body_ang_vel.weight = 1.0
        self.rewards.action_rate_l2.weight = -0.1
        self.rewards.joint_limit.weight = -10.0
        self.rewards.self_collisions.weight = -1.0
        self.terminations.ee_body_pos.params["body_names"] = self.limb_end_body_names


@configclass
class DR02MimicWoStateEstimationEnvCfg(DR02MimicEnvCfg):
    """DR02 Mimic task without selected state-estimation observations."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None
