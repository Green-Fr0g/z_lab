"""Attach world-space height queries to the static SSR terrain."""

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator, TerrainGeneratorCfg, TerrainImporter

from .heightmap import TerrainHeightMap
from .mesh_terrains import gap_terrain


class SSRTerrainGenerator(TerrainGenerator):
    """Record curriculum column names and gap bounds during tile placement."""

    def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
        self._gap_tiles: list[tuple[float, float, float, float, float]] = []
        self.column_names = [""] * cfg.num_cols if cfg.curriculum else []
        super().__init__(cfg, device)
        self.terrain_mesh.metadata["column_names"] = tuple(self.column_names)
        self.terrain_mesh.metadata["gap_tiles"] = tuple(self._gap_tiles)

    def _add_sub_terrain(
        self, mesh: trimesh.Trimesh, origin: np.ndarray, row: int, col: int, sub_terrain_cfg: SubTerrainBaseCfg
    ) -> None:
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        # Isaac Lab uses the same sub-terrain configuration for every row of a curriculum column.
        if self.cfg.curriculum and row == 0:
            self.column_names[col] = next(name for name, cfg in self.cfg.sub_terrains.items() if cfg is sub_terrain_cfg)
        if sub_terrain_cfg.function is gap_terrain:
            length, width = self.cfg.size
            x = (row - self.cfg.num_rows / 2) * length
            y = (col - self.cfg.num_cols / 2) * width
            self._gap_tiles.append((x, x + length, y, y + width, float(origin[2])))


class SSRTerrainImporter(TerrainImporter):
    """Share one terrain raster across all environments and curriculum levels."""

    height_map: TerrainHeightMap
    column_names: tuple[str, ...]
    """Actual sub-terrain names in column order. Empty for randomized layouts."""

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        super().import_mesh(name, mesh)
        if name == "terrain":
            self.column_names = mesh.metadata["column_names"]
            self.height_map = TerrainHeightMap(mesh, self.device)
