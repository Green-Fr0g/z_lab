"""Display the SSR training terrain curriculum in Isaac Lab."""

import argparse
from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg

from z_lab.tasks.ssr.ssr_env_cfg import SceneCfg


def main() -> None:
    terrain = SceneCfg(num_envs=1, env_spacing=0.0).terrain
    generator = terrain.terrain_generator
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--level",
        type=int,
        choices=range(generator.num_rows),
        metavar="LEVEL",
        help="Focus the initial view on one difficulty row (0–19). By default, show the full grid.",
    )
    parser.add_argument("--max-steps", type=int, help="Close after this many simulation steps.")
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["newton_gl"])
    args = parser.parse_args()

    # MJWarp requires a joint; the preview scene contains only static terrain.
    sim_cfg = SimulationCfg(physics=NewtonCfg(solver_cfg=XPBDSolverCfg()))
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
    scene_cfg.terrain = terrain

    tile_x, tile_y = generator.size
    grid_x = generator.num_rows * tile_x
    grid_y = generator.num_cols * tile_y
    if args.level is None:
        target = (0.0, 0.0, 0.0)
        eye = (0.35 * grid_x, -1.6 * grid_y, 0.75 * grid_x)
    else:
        row_x = (args.level + 0.5) * tile_x - grid_x / 2
        target = (row_x, 0.0, 0.0)
        eye = (row_x - 0.65 * grid_y, -0.25 * grid_y, grid_y)

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(scene_cfg)
        sim.set_camera_view(eye, target)
        sim.reset()
        print(f"SSR terrain grid: {scene.terrain.terrain_origins.shape[:2]} (levels, columns)")
        height_map = scene.terrain.height_map
        print(f"Height map: {tuple(height_map.heights.shape)}, {height_map.resolution} m per cell")
        steps = 0
        while sim.is_running() and (args.max_steps is None or steps < args.max_steps):
            sim.step()
            steps += 1


if __name__ == "__main__":
    main()
