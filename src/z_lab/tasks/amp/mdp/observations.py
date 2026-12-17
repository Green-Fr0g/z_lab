"""AMP discriminator observations matching AMP_mjlab's body-frame features."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _body_data(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg):
    asset = env.scene[body_cfg.name]
    anchor_pos = asset.data.body_link_pos_w.torch[:, anchor_cfg.body_ids[0]]
    anchor_quat = asset.data.body_link_quat_w.torch[:, anchor_cfg.body_ids[0]]
    body_pos = asset.data.body_link_pos_w.torch[:, body_cfg.body_ids]
    body_quat = asset.data.body_link_quat_w.torch[:, body_cfg.body_ids]
    return asset, anchor_pos, anchor_quat, body_pos, body_quat


def amp_feature(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Pass the complete raw NPZ-like robot data to the AMP algorithm.

    The vector concatenates, in order: all joint positions, all joint
    velocities, all body positions, all body quaternions, all body linear
    velocities, and all body angular velocities. Feature selection and
    conversion are performed by the AMP loader's ``AMPFeature`` on retrieval.
    """
    data = env.scene[asset_cfg.name].data
    return torch.cat(
        (
            data.joint_pos.torch.flatten(start_dim=1),
            data.joint_vel.torch.flatten(start_dim=1),
            data.body_link_pos_w.torch.flatten(start_dim=1),
            data.body_link_quat_w.torch.flatten(start_dim=1),
            data.body_link_lin_vel_w.torch.flatten(start_dim=1),
            data.body_link_ang_vel_w.torch.flatten(start_dim=1),
        ),
        dim=-1,
    )


def robot_body_pos_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg):
    _, anchor_pos, anchor_quat, body_pos, body_quat = _body_data(env, anchor_cfg, body_cfg)
    count = body_pos.shape[1]
    pos_b, _ = subtract_frame_transforms(
        anchor_pos[:, None].expand(-1, count, -1),
        anchor_quat[:, None].expand(-1, count, -1),
        body_pos,
        body_quat,
    )
    return pos_b.reshape(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg):
    _, anchor_pos, anchor_quat, body_pos, body_quat = _body_data(env, anchor_cfg, body_cfg)
    count = body_pos.shape[1]
    _, ori_b = subtract_frame_transforms(
        anchor_pos[:, None].expand(-1, count, -1),
        anchor_quat[:, None].expand(-1, count, -1),
        body_pos,
        body_quat,
    )
    # The first two columns express the body X/Y axes in anchor coordinates.
    return matrix_from_quat(ori_b)[..., :, :2].reshape(env.num_envs, -1)


def robot_body_lin_vel_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg):
    del anchor_cfg
    asset = env.scene[body_cfg.name]
    vel_w = asset.data.body_link_lin_vel_w.torch[:, body_cfg.body_ids]
    quat_w = asset.data.body_link_quat_w.torch[:, body_cfg.body_ids]
    return quat_apply_inverse(quat_w.reshape(-1, 4), vel_w.reshape(-1, 3)).reshape(env.num_envs, -1)


def robot_body_ang_vel_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg):
    del anchor_cfg
    asset = env.scene[body_cfg.name]
    vel_w = asset.data.body_link_ang_vel_w.torch[:, body_cfg.body_ids]
    quat_w = asset.data.body_link_quat_w.torch[:, body_cfg.body_ids]
    return quat_apply_inverse(quat_w.reshape(-1, 4), vel_w.reshape(-1, 3)).reshape(env.num_envs, -1)
