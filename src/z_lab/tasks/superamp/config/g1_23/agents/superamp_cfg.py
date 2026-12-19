"""Registered training configs for the G1 23-DOF SuperAmp tasks."""

from isaaclab.utils import configclass

from z_lab.assets.robots.g1_23 import G1_23DOF_AMP_LINK_NAMES, G1_23DOF_ANCHOR_LINK_NAME
from z_lab.tasks.amp.config.g1_23.amp_env_cfg import RECOVERY_CLIP_NAME
from z_lab.tasks.superamp.rl_cfg import SuperAmpFeatureCfg, SuperAmpRunnerCfg


@configclass
class G1_23DOFSuperAmpGenCoordRunnerCfg(SuperAmpRunnerCfg):
    """Train a G1 23-DOF policy with generalized-coordinate dynamics."""

    experiment_name = "g1_23dof_superamp_gencoord"
    representation = "gencoord"
    amp_exclude_motion_names = (RECOVERY_CLIP_NAME,)
    feature = SuperAmpFeatureCfg(
        anchor_name=G1_23DOF_ANCHOR_LINK_NAME,
        body_names=list(G1_23DOF_AMP_LINK_NAMES),
    )


@configclass
class G1_23DOFSuperAmpMaxCoordRunnerCfg(SuperAmpRunnerCfg):
    """Train a G1 23-DOF policy with maximal-coordinate dynamics."""

    experiment_name = "g1_23dof_superamp_maxcoord"
    representation = "maxcoord"
    amp_exclude_motion_names = (RECOVERY_CLIP_NAME,)
    feature = SuperAmpFeatureCfg(
        anchor_name=G1_23DOF_ANCHOR_LINK_NAME,
        body_names=list(G1_23DOF_AMP_LINK_NAMES),
    )
