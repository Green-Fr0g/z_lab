"""Unitree G1 23-DOF environment for SSR terrain traversal."""

from isaaclab.sensors import MultiMeshRayCasterCameraCfg
from isaaclab.utils import configclass

from z_lab.assets.robots.g1_23 import (
    G1_23DOF_AMP_LINK_NAMES,
    G1_23DOF_ANCHOR_LINK_NAME,
    G1_23DOF_CFG,
    G1_23DOF_ROOT_LINK_NAME,
    G1_23DOF_SSR_DOF_ORDER,
)
from z_lab.tasks.ssr.ssr_env_cfg import SSREnvCfg

from .symmetry import G1_23_SSR_JOINT_SIGNS


@configclass
class UnitreeG123SSREnvCfg(SSREnvCfg):
    root_body_name = G1_23DOF_ROOT_LINK_NAME
    anchor_body_name = G1_23DOF_ANCHOR_LINK_NAME
    amp_body_names = G1_23DOF_AMP_LINK_NAMES
    foot_body_names = ["right_ankle_roll_link", "left_ankle_roll_link"]
    sole_offset = (0.04, 0.0, -0.035)
    joint_names = G1_23DOF_SSR_DOF_ORDER
    symmetry_joint_signs: dict[str, int] = G1_23_SSR_JOINT_SIGNS

    # SSR Table 14, extending the arm scale to both wrists.
    action_scale = {
        ".*_(hip|knee|ankle).*": 0.25,
        "waist_yaw_joint": 0.2,
        ".*_(shoulder|elbow|wrist).*": 0.2,
    }

    def __post_init__(self):
        super().__post_init__()

        # ------------------------------scene------------------------------
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.depth_camera.prim_path = f"{{ENV_REGEX_NS}}/Robot/{self.anchor_body_name}"
        # G1 D435 housing relative to torso_link, pitched down 47.6 degrees.
        self.scene.depth_camera.offset = MultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=(0.0576235, 0.01753, 0.42987),
            rot=(0.0, 0.40354529635, 0.0, 0.91495966785),
            convention="world",
        )
        # The head shell shares torso_link. Keep the torso and logo, excluding the camera housing.
        self.scene.depth_camera.mesh_prim_paths = [
            self.scene.terrain.prim_path,
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/(?!torso_link/)[^/]+/visuals",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/torso_link_23dof_rev_1_0",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/logo_link",
                track_mesh_transforms=True,
            ),
        ]

        # ------------------------------actions------------------------------
        self.actions.joint_position.joint_names = self.joint_names
        self.actions.joint_position.scale = self.action_scale

        # ------------------------------observations------------------------------

        # Policy
        self.observations.policy.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel_rel.params["asset_cfg"].joint_names = self.joint_names

        # Task critic
        self.observations.critic_task.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic_task.joint_vel_rel.params["asset_cfg"].joint_names = self.joint_names

        # Style critic
        self.observations.critic_style.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic_style.body_pos_b.params["anchor_cfg"].body_names = [self.root_body_name]
        self.observations.critic_style.body_pos_b.params["body_cfg"].body_names = self.amp_body_names
        self.observations.critic_style.body_ori_b.params["anchor_cfg"].body_names = [self.root_body_name]
        self.observations.critic_style.body_ori_b.params["body_cfg"].body_names = self.amp_body_names

        # Foothold critic
        self.observations.critic_foothold.feet_height_map.params["asset_cfg"].body_names = self.foot_body_names
        self.observations.critic_foothold.feet_height_map.params["offset"] = self.sole_offset

        # Foothold prediction
        self.observations.foothold.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.foothold.joint_vel_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.foothold.feet_lin_vel.params["asset_cfg"].body_names = self.foot_body_names
        self.observations.foothold.feet_lin_vel.params["offset"] = self.sole_offset
        self.observations.foothold.feet_contact.params["sensor_cfg"].body_names = self.foot_body_names
        self.observations.foothold.feet_pos.params["asset_cfg"].body_names = self.foot_body_names
        self.observations.foothold.feet_pos.params["offset"] = self.sole_offset
        self.observations.foothold.feet_height_map.params["asset_cfg"].body_names = self.foot_body_names
        self.observations.foothold.feet_height_map.params["offset"] = self.sole_offset

        # Foothold labels and sole support
        self.observations.foothold_label.feet_pos_w.params["asset_cfg"].body_names = self.foot_body_names
        self.observations.foothold_label.feet_pos_w.params["offset"] = self.sole_offset
        self.observations.foothold_label.feet_contact.params["sensor_cfg"].body_names = self.foot_body_names
        self.observations.feet_support_deficiency.feet_support_deficiency.params[
            "asset_cfg"
        ].body_names = self.foot_body_names
        self.observations.feet_support_deficiency.feet_support_deficiency.params["offset"] = self.sole_offset

        # ------------------------------events------------------------------
        self.events.physics_material.params["asset_cfg"].body_names = self.foot_body_names
        self.events.add_base_mass.params["asset_cfg"].body_names = [self.root_body_name]
        self.events.base_com.params["asset_cfg"].body_names = [self.root_body_name]

        # ------------------------------reward parameters------------------------------

        # Joints
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_torque_l2.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_deviation_l1.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.joint_torque_limits.params["asset_cfg"].joint_names = self.joint_names
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.joint_names

        # Feet
        self.rewards.single_support.params["sensor_cfg"].body_names = self.foot_body_names
        self.rewards.feet_impact_velocity.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.feet_impact_velocity.params["sensor_cfg"].body_names = self.foot_body_names
        self.rewards.feet_impact_velocity.params["offset"] = self.sole_offset
        self.rewards.feet_slip.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.feet_slip.params["sensor_cfg"].body_names = self.foot_body_names
        self.rewards.feet_slip.params["offset"] = self.sole_offset
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = self.foot_body_names
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = self.foot_body_names
        self.rewards.feet_lateral_distance_exp.params["asset_cfg"].body_names = self.foot_body_names
        self.rewards.feet_lateral_distance_exp.params["offset"] = self.sole_offset

        # ------------------------------terminations------------------------------
        self.terminations.base_contact.params["sensor_cfg"].body_names = [self.root_body_name, self.anchor_body_name]
        self.terminations.foot_in_gap.params["asset_cfg"].body_names = self.foot_body_names
