"""SSR training terrain dimensions and difficulty ranges from Appendix A.1."""

from isaaclab.terrains import (
    HfRandomUniformTerrainCfg,
    MeshPlaneTerrainCfg,
    SubTerrainBaseCfg,
    TerrainGeneratorCfg,
)
from isaaclab.utils import configclass

from . import mesh_terrains
from .importer import SSRTerrainGenerator


@configclass
class FlatTerrainCfg(MeshPlaneTerrainCfg):
    proportion: float = 0.1


@configclass
class RoughTerrainCfg(HfRandomUniformTerrainCfg):
    noise_range: tuple[float, float] = (0.02, 0.10)
    noise_step: float = 0.02
    border_width: float = 0.1


@configclass
class SlopeTerrainCfg(SubTerrainBaseCfg):
    function = mesh_terrains.slope_terrain
    incline_range: tuple[float, float] = (0.0, 20.0)
    descending: bool = False


@configclass
class StairsTerrainCfg(SubTerrainBaseCfg):
    function = mesh_terrains.stairs_terrain
    tread_range: tuple[float, float] = (0.40, 0.25)
    riser_range: tuple[float, float] = (0.05, 0.30)
    num_steps: int = 10
    descending: bool = False


@configclass
class DiscreteTerrainCfg(SubTerrainBaseCfg):
    function = mesh_terrains.discrete_terrain
    height_range: tuple[float, float] = (0.05, 0.20)


@configclass
class GapTerrainCfg(SubTerrainBaseCfg):
    function = mesh_terrains.gap_terrain
    width_range: tuple[float, float] = (0.10, 0.80)
    depth_range: tuple[float, float] = (0.30, 0.60)


@configclass
class PlatformTerrainCfg(SubTerrainBaseCfg):
    function = mesh_terrains.platform_terrain
    height_range: tuple[float, float] = (0.05, 0.40)
    descending: bool = False


SSR_TERRAINS_CFG = TerrainGeneratorCfg(
    class_type=SSRTerrainGenerator,
    seed=0,
    curriculum=True,
    size=(8.0, 4.0),
    num_rows=mesh_terrains.NUM_LEVELS,
    num_cols=10,
    sub_terrains={
        "slope_up": SlopeTerrainCfg(proportion=0.1),
        "slope_down": SlopeTerrainCfg(proportion=0.1, descending=True),
        "stairs_up": StairsTerrainCfg(proportion=0.1),
        "stairs_down": StairsTerrainCfg(proportion=0.1, descending=True),
        "discrete": DiscreteTerrainCfg(proportion=0.1),
        "gap": GapTerrainCfg(proportion=0.1),
        "platform_up": PlatformTerrainCfg(proportion=0.1),
        "platform_down": PlatformTerrainCfg(proportion=0.1, descending=True),
        "flat": FlatTerrainCfg(proportion=0.1),
        "rough": RoughTerrainCfg(proportion=0.1),
    },
)
