"""RSL-RL training configuration for SSR on G1 23-DOF."""

from isaaclab.utils import configclass

from z_lab.assets import Z_LAB_ASSETS_DIR
from z_lab.assets.robots.g1_23 import G1_23DOF_AMP_LINK_NAMES, G1_23DOF_ROOT_LINK_NAME, G1_23DOF_SSR_DOF_ORDER
from z_lab.tasks.amp.rl_cfg import RslRlAMPFeatureCfg
from z_lab.tasks.ssr.rl_cfg import RslRlSSRPpoAlgorithmCfg, RslRlSSRRunnerCfg

_MOTION_DIR = Z_LAB_ASSETS_DIR / "motions" / "ssr" / "g1_23"


@configclass
class G1_23DOFSSRRunnerCfg(RslRlSSRRunnerCfg):
    """Train the G1 23-DOF SSR task with five terrain-specific discriminators."""

    experiment_name = "g1_23dof_ssr"
    max_iterations = 50_000
    save_interval = 500
    algorithm = RslRlSSRPpoAlgorithmCfg(
        amp_motion_files={
            "slope": str(_MOTION_DIR / "walk"),
            "stairs": str(_MOTION_DIR / "stairs"),
            "step": str(_MOTION_DIR / "step"),
            "gap": str(_MOTION_DIR / "gap"),
            "platform": str(_MOTION_DIR / "climb"),
        },
        terrain_discriminator_ids={
            "slope_up": 0,
            "slope_down": 0,
            "flat": 0,
            "rough": 0,
            "stairs_up": 1,
            "stairs_down": 1,
            "discrete": 2,
            "gap": 3,
            "platform_up": 4,
            "platform_down": 4,
        },
        feature=RslRlAMPFeatureCfg(
            joints_names=list(G1_23DOF_SSR_DOF_ORDER),
            body_names=list(G1_23DOF_AMP_LINK_NAMES),
            anchor_name=G1_23DOF_ROOT_LINK_NAME,
        ),
    )
