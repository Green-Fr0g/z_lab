"""Convert motion_data G1-23 MuJoCo clips to RSL-RL AMP raw NPZ files."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def convert_clip(model: mujoco.MjModel, source: Path, target: Path, fps: int) -> int:
    """Resample a single clip, then differentiate world poses at the control rate."""
    with np.load(source, allow_pickle=False) as motion:
        if motion["robot"].item() != "g1_23":
            raise ValueError(f"Unexpected robot in {source}")
        names = motion["joint_names"].tolist()
        qpos = motion["qpos"].astype(np.float64)
        source_fps = motion["fps"].item()
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    bodies = [model.body(i).name for i in range(1, model.nbody)]
    if set(joints) != set(names) or qpos.shape != (len(qpos), model.nq) or not np.isfinite(qpos).all():
        raise ValueError(f"Invalid G1 joint names or qpos in {source}")
    source_times = np.arange(len(qpos)) / source_fps
    times = np.arange(int(np.floor(source_times[-1] * fps)) + 1) / fps
    if len(times) < 5:
        raise ValueError(f"Clip too short for AMP in {source}")
    poses = interp1d(source_times, qpos, axis=0)(times)
    root = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
    poses[:, 3:7] = Slerp(source_times, root)(times).as_quat()[:, [3, 0, 1, 2]]
    poses[:, 7:] = poses[:, [7 + names.index(name) for name in joints]]

    data = mujoco.MjData(model)
    positions = np.empty((len(times), len(bodies), 3))
    rotations = np.empty((len(times), len(bodies), 4))
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        positions[i] = data.xpos[1:]
        rotations[i] = data.xquat[1:, [1, 2, 3, 0]]

    # World angular velocity from R(t+dt) R(t-dt)^T, one-sided at the boundaries.
    indices = np.arange(len(times))
    left = np.maximum(indices - 1, 0)
    right = np.minimum(indices + 1, len(times) - 1)
    before = Rotation.from_quat(rotations[left].reshape(-1, 4))
    after = Rotation.from_quat(rotations[right].reshape(-1, 4))
    angular = (after * before.inv()).as_rotvec().reshape(positions.shape)
    angular *= (fps / (right - left))[:, None, None]

    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        fps=[fps],
        robot_name="g1_23",
        root_link_name=bodies[0],
        dof_names=joints,
        body_names=bodies,
        dof_positions=poses[:, 7:].astype(np.float32),
        dof_velocities=np.gradient(poses[:, 7:], 1 / fps, axis=0).astype(np.float32),
        body_positions=positions.astype(np.float32),
        body_rotations=rotations.astype(np.float32),
        body_linear_velocities=np.gradient(positions, 1 / fps, axis=0).astype(np.float32),
        body_angular_velocities=angular.astype(np.float32),
    )
    return len(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion_data", type=Path, help="Root of the motion_data repository.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "assets/motions/ssr/g1_23")
    parser.add_argument("--fps", type=int, default=50)
    args = parser.parse_args()
    assets = args.motion_data / "assets"
    root = assets / "data/g1_23"
    clips = sorted(root.rglob("motion.npz"))
    if not clips or args.fps <= 0:
        parser.error("Expected motion_data assets and a positive output frame rate.")
    model = mujoco.MjModel.from_xml_path(str(assets / "robots/g1_23.xml"))
    frames = 0
    for source in clips:
        relative = source.parent.relative_to(root)
        category = relative.parts[0]
        group = Path("stairs", category) if category in ("up_stair", "down_stair") else Path(category)
        target = args.output / group / ("__".join(relative.parts[1:]) + ".npz")
        frames += convert_clip(model, source, target, args.fps)
    print(f"Converted {len(clips)} clips ({frames} frames at {args.fps} Hz) to {args.output}")


if __name__ == "__main__":
    main()
