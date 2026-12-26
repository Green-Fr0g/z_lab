"""Attach world-space height queries to the static SSR terrain."""

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator, TerrainGeneratorCfg, TerrainImporter

from .heightmap import TerrainHeightMap
from .mesh_terrains import gap_terrain


class SSRTerrainGenerator(TerrainGenerator):
    """Record gap tile bounds during placement, including randomized layouts."""

    def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
        self._gap_tiles: list[tuple[float, float, float, float, float]] = []
        super().__init__(cfg, device)
        self.terrain_mesh.metadata["gap_tiles"] = tuple(self._gap_tiles)

    def _add_sub_terrain(
        self, mesh: trimesh.Trimesh, origin: np.ndarray, row: int, col: int, sub_terrain_cfg: SubTerrainBaseCfg
    ) -> None:
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        if sub_terrain_cfg.function is gap_terrain:
            length, width = self.cfg.size
            x = (row - self.cfg.num_rows / 2) * length
            y = (col - self.cfg.num_cols / 2) * width
            self._gap_tiles.append((x, x + length, y, y + width, float(origin[2])))


class SSRTerrainImporter(TerrainImporter):
    """Share one terrain raster across all environments and curriculum levels."""

    height_map: TerrainHeightMap

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        super().import_mesh(name, mesh)
        if name == "terrain":
            self.height_map = TerrainHeightMap(mesh, self.device)
