"""Mesh generators for the five SSR terrain families."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import trimesh

if TYPE_CHECKING:
    from .terrains_cfg import DiscreteTerrainCfg, GapTerrainCfg, PlatformTerrainCfg, SlopeTerrainCfg, StairsTerrainCfg


NUM_LEVELS = 20
BASE_THICKNESS = 0.60


def _level_value(difficulty: float, limits: tuple[float, float]) -> float:
    # Isaac Lab samples within each row's difficulty interval. Snap to the row so both endpoints are present.
    level = min(int(difficulty * NUM_LEVELS), NUM_LEVELS - 1)
    return limits[0] + (limits[1] - limits[0]) * level / (NUM_LEVELS - 1)


def slope_terrain(difficulty: float, cfg: SlopeTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create an ascending or descending slope with a flat center reset area."""
    length, width = cfg.size
    rise = 2.5 * math.tan(math.radians(_level_value(difficulty, cfg.incline_range)))
    if cfg.descending:
        rise = -rise
    center = length / 2.0
    bottom = -abs(rise) - BASE_THICKNESS
    left_ramp = trimesh.creation.box(bounds=((center - 3.0, 0, bottom), (center - 0.5, width, 0)))
    right_ramp = trimesh.creation.box(bounds=((center + 0.5, 0, bottom), (center + 3.0, width, 0)))
    # Keep the inner top edges level with the center platform.
    for ramp, height in ((left_ramp, -rise), (right_ramp, rise)):
        distance = np.abs(ramp.vertices[:, 0] - center)
        z = ramp.vertices[:, 2]
        ramp.vertices[(distance == distance.max()) & (z == z.max()), 2] = height
    meshes = [
        trimesh.creation.box(bounds=((0, 0, bottom), (center - 3.0, width, -rise))),
        left_ramp,
        trimesh.creation.box(bounds=((center - 0.5, 0, bottom), (center + 0.5, width, 0))),
        right_ramp,
        trimesh.creation.box(bounds=((center + 3.0, 0, bottom), (length, width, rise))),
    ]
    return meshes, np.array([center, width / 2.0, 0.0])


def stairs_terrain(difficulty: float, cfg: StairsTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create a straight flight of stairs with flat approach and exit areas."""
    length, width = cfg.size
    tread = _level_value(difficulty, cfg.tread_range)
    riser = _level_value(difficulty, cfg.riser_range)
    direction = -1 if cfg.descending else 1
    start_z = cfg.num_steps * riser if cfg.descending else 0.0
    meshes = [trimesh.creation.box(bounds=((0, 0, -BASE_THICKNESS), (2.0, width, start_z)))]
    for step in range(1, cfg.num_steps + 1):
        left = 2.0 + (step - 1) * tread
        right = length if step == cfg.num_steps else 2.0 + step * tread
        top = start_z + direction * step * riser
        meshes.append(trimesh.creation.box(bounds=((left, 0, -BASE_THICKNESS), (right, width, top))))
    return meshes, np.array([1.0, width / 2.0, start_z])


def discrete_terrain(difficulty: float, cfg: DiscreteTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create staggered raised blocks with open routes between them."""
    length, width = cfg.size
    height = _level_value(difficulty, cfg.height_range)
    meshes = [trimesh.creation.box(bounds=((0, 0, -BASE_THICKNESS), (length, width, 0)))]
    for row in range(5):
        for col in range(5):
            x = 2.15 + 0.8 * row + 0.12 * ((col + row) % 2)
            y = width * (col + (0.58 if row % 2 else 0.42)) / 5
            block_height = height if (row + col) % 3 else 0.6 * height
            meshes.append(
                trimesh.creation.box(
                    extents=(0.44 + 0.06 * (col % 3), 0.48 + 0.07 * (row % 3), block_height + 0.01),
                    transform=trimesh.transformations.translation_matrix((x, y, (block_height - 0.01) / 2)),
                )
            )
    return meshes, np.array([1.0, width / 2.0, 0.0])


def gap_terrain(difficulty: float, cfg: GapTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Cut a full-width trench across the direction of travel."""
    length, width = cfg.size
    half_gap = _level_value(difficulty, cfg.width_range) / 2
    depth = _level_value(difficulty, cfg.depth_range)
    left, right = length / 2 - half_gap, length / 2 + half_gap
    bottom = -depth - BASE_THICKNESS
    meshes = [
        trimesh.creation.box(bounds=((0, 0, bottom), (left, width, 0))),
        trimesh.creation.box(bounds=((left, 0, bottom), (right, width, -depth))),
        trimesh.creation.box(bounds=((right, 0, bottom), (length, width, 0))),
    ]
    return meshes, np.array([1.0, width / 2.0, 0.0])


def platform_terrain(difficulty: float, cfg: PlatformTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Create a single step up or down with a straight edge."""
    length, width = cfg.size
    height = _level_value(difficulty, cfg.height_range)
    edge = length / 2
    start_z, end_z = (height, 0.0) if cfg.descending else (0.0, height)
    meshes = [
        trimesh.creation.box(bounds=((0, 0, -BASE_THICKNESS), (edge, width, start_z))),
        trimesh.creation.box(bounds=((edge, 0, -BASE_THICKNESS), (length, width, end_z))),
    ]
    return meshes, np.array([1.0, width / 2.0, start_z])
