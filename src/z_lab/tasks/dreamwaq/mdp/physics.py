"""Newton physics for DreamWaQ on rough terrain."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCfg

from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg
from isaaclab_tasks.utils import PresetCfg


@configclass
class DreamWaQPhysicsCfg(PresetCfg):
    """Use the Newton MJWarp preset from Isaac Lab's rough velocity task."""

    newton_mjwarp: NewtonCfg = RoughPhysicsCfg().newton_mjwarp
    default: NewtonCfg = newton_mjwarp
