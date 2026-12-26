"""Cell-centered height and gap queries for the SSR terrain mesh."""

import math

import torch
import trimesh
import warp as wp

from isaaclab.utils.warp import convert_to_warp_mesh


@wp.kernel
def _rasterize(
    mesh: wp.uint64,
    origin: wp.vec3,
    resolution: float,
    ray_length: float,
    heights: wp.array2d(dtype=float),
    valid: wp.array2d(dtype=bool),
):
    i, j = wp.tid()
    start = origin + wp.vec3((float(i) + 0.5) * resolution, (float(j) + 0.5) * resolution, 0.0)
    hit = wp.mesh_query_ray(mesh, start, wp.vec3(0.0, 0.0, -1.0), ray_length)
    valid[i, j] = hit.result
    if hit.result:
        heights[i, j] = start[2] - hit.t


class TerrainHeightMap:
    """Sample the top surface once at 2.5 cm intervals in world X and Y."""

    resolution = 0.025

    def __init__(self, mesh: trimesh.Trimesh, device: str):
        lower, upper = mesh.bounds
        shape = tuple(round(span / self.resolution) for span in mesh.extents[:2])
        terrain = convert_to_warp_mesh(mesh.vertices, mesh.faces, device)
        heights = wp.zeros(shape, dtype=float, device=device)
        valid = wp.empty(shape, dtype=bool, device=device)
        wp.launch(
            _rasterize,
            dim=shape,
            inputs=[terrain.id, wp.vec3(lower[0], lower[1], upper[2] + 1.0), self.resolution, mesh.extents[2] + 2.0],
            outputs=[heights, valid],
            device=device,
        )
        wp.synchronize_device(device)
        self.heights = wp.to_torch(heights)
        self.valid = wp.to_torch(valid)
        self.origin_xy = self.heights.new_tensor(lower[:2])
        self.gap_floor = torch.zeros_like(self.valid)
        for x0, x1, y0, y1, rim in mesh.metadata["gap_tiles"]:
            # Only classify cells whose centers lie inside this gap tile.
            i0, i1 = (math.ceil((x - lower[0]) / self.resolution - 0.5) for x in (x0, x1))
            j0, j1 = (math.ceil((y - lower[1]) / self.resolution - 0.5) for y in (y0, y1))
            region = (slice(i0, i1), slice(j0, j1))
            self.gap_floor[region] = self.valid[region] & (self.heights[region] < rim - 1e-4)

    def query(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return nearest height [m], hit validity and gap-floor mask for world XY points [..., 2]."""
        x, y = ((xy_w - self.origin_xy) / self.resolution).unbind(-1)
        nx, ny = self.heights.shape
        inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        i = x.long().clamp_(0, nx - 1)
        j = y.long().clamp_(0, ny - 1)
        valid = inside & self.valid[i, j]
        return self.heights[i, j].masked_fill(~valid, 0.0), valid, inside & self.gap_floor[i, j]
