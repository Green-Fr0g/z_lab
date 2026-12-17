"""G1_23 environment settings for the AMP_mjlab flat locomotion task."""

from isaaclab.utils import configclass

from z_lab.assets import Z_LAB_ASSETS_DIR
from z_lab.assets.robots.g1_23 import (
    G1_23DOF_ACTION_SCALE,
    G1_23DOF_AMP_DOF_ORDER,
    G1_23DOF_AMP_LINK_NAMES,
    G1_23DOF_ANCHOR_LINK_NAME,
    G1_23DOF_CFG,
    G1_23DOF_IMU_OFFSET,
    G1_23DOF_ROOT_LINK_NAME,
)
from z_lab.tasks.amp.amp_env_cfg import AmpEnvCfg

MOTION_DIR = Z_LAB_ASSETS_DIR / "motions" / "amp" / "g1_23" / "npz"
RECOVERY_CLIP_NAME = "fallAndGetUp1_subject1_frames409_1948"


@configclass
class UnitreeG123AmpEnvCfg(AmpEnvCfg):
    """Flat velocity-conditioned AMP using the prepared 23-DOF G1 motion set."""

    amp_body_names = G1_23DOF_AMP_LINK_NAMES
    joint_names = G1_23DOF_AMP_DOF_ORDER
    anchor_link_name = G1_23DOF_ANCHOR_LINK_NAME
    root_link_name = G1_23DOF_ROOT_LINK_NAME
    foot_links = ["left_ankle_roll_link", "right_ankle_roll_link"]
    shoulder_links = ["left_shoulder_roll_link", "right_shoulder_roll_link"]
    standing_shoulder_height = 1.089
    amp_action_scale = G1_23DOF_ACTION_SCALE

    def __post_init__(self):
        super().__post_init__()

        # ------------------------------scene------------------------------
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # ------------------------------actions------------------------------
        self.actions.joint_pos.joint_names = self.joint_names
        self.actions.joint_pos.scale = self.amp_action_scale

        # ------------------------------observations------------------------------

        # actor related
        self.observations.actor.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.actor.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # critic related
        self.observations.critic.base_lin_vel.params["offset"] = G1_23DOF_IMU_OFFSET
        self.observations.critic.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.body_pos_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.critic.body_pos_b.params["body_cfg"].body_names = self.amp_body_names
        self.observations.critic.body_ori_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.critic.body_ori_b.params["body_cfg"].body_names = self.amp_body_names

        # AMP discriminator related
        self.observations.amp.body_pos_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.amp.body_pos_b.params["body_cfg"].body_names = self.amp_body_names
        self.observations.amp.body_ori_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.amp.body_ori_b.params["body_cfg"].body_names = self.amp_body_names
        self.observations.amp.body_lin_vel_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.amp.body_lin_vel_b.params["body_cfg"].body_names = self.amp_body_names
        self.observations.amp.body_ang_vel_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.amp.body_ang_vel_b.params["body_cfg"].body_names = self.amp_body_names

        # ------------------------------rewards------------------------------

        # termination related
        self.rewards.is_terminated.weight = -200.0

        # track related
        self.rewards.track_anchor_linear_velocity.weight = 1.0
        self.rewards.track_anchor_angular_velocity.weight = 1.0
        self.rewards.track_anchor_linear_velocity.params["delay_env_rew_ratio"] = 0.0
        self.rewards.track_anchor_angular_velocity.params["delay_env_rew_ratio"] = 0.0

        # root related
        self.rewards.track_shoulder_height.weight = 1.0
        self.rewards.root_xy_movement.weight = -1.0
        self.rewards.body_ang_vel_xy_l2.weight = 0.5
        self.rewards.body_ang_vel_xy_l2.params["delay_env_rew_ratio"] = 0.0

        # joint related
        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.joint_pos_limits.weight = -10.0
        self.rewards.action_rate_l2.weight = -0.01

        # feet related
        self.rewards.foot_slip.weight = -0.25
        self.rewards.self_collisions.weight = -0.1

        # ------------------------------params------------------------------

        # track related
        self.rewards.track_anchor_linear_velocity.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.track_anchor_angular_velocity.params["anchor_cfg"].body_names = [self.anchor_link_name]

        # root related
        self.rewards.body_ang_vel_xy_l2.params["body_cfg"].body_names = [self.root_link_name]
        self.rewards.track_shoulder_height.params["asset_cfg"].body_names = self.shoulder_links
        self.rewards.track_shoulder_height.params["target_height"] = self.standing_shoulder_height

        # joint related
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.joint_names

        # feet related
        self.rewards.foot_slip.params["asset_cfg"].body_names = self.foot_links
        self.rewards.foot_slip.params["sensor_cfg"].body_names = self.foot_links
        self.rewards.foot_slip.params["offset"] = (0.04, 0.0, -0.035)

        # ------------------------------events------------------------------

        # reference motion initialization and reset
        self.events.reset_from_motion.params["motion_dir"] = str(MOTION_DIR)
        self.events.reset_from_motion.params["recovery_motion_names"] = (RECOVERY_CLIP_NAME,)
        self.events.reset_from_motion.params["root_name"] = self.root_link_name

        self.events.base_com.params["asset_cfg"].body_names = [self.anchor_link_name]

        # recovery assistance: world +Z force in N, decayed over control steps
        self.events.recovery_assist.params["asset_cfg"].body_names = [self.anchor_link_name]
        self.events.recovery_assist.params["initial_force"] = 200.0
        # Global control steps; 24 steps per training iteration.
        self.events.recovery_assist.params["start_steps"] = 1000 * 24

        # feet material randomization
        self.events.randomize_rigid_body_material.params["asset_cfg"].body_names = list(self.foot_links)
