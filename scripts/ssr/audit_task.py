"""Run the G1 SSR task audit with Newton, without a policy or optimizer."""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import torch
import warp as wp
from rsl_rl.storage.amp_loader import AMPFeature
from ssr.storage.foothold import foothold_labels

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_apply_yaw

from isaaclab_tasks.utils import load_cfg_from_registry

import z_lab.tasks  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TASK = "ZLab-SSR-Unitree-G1-23DOF"


def depth_sample(env, obs):
    camera = env.scene["depth_camera"]
    params = env.cfg.observations.depth.depth_image.params
    top, bottom, left, right = params["crop"]
    raw = camera.data.output["distance_to_image_plane"].torch[..., 0]
    mesh = camera.data.image_mesh_ids.torch[..., 0]
    crop = (slice(None), slice(top, raw.size(1) - bottom), slice(left, raw.size(2) - right))
    clean = raw[crop].clamp(*params["depth_range"])
    noisy = obs["depth"][:, 0]
    mask = (mesh[crop] > 0) & (raw[crop] > 0) & (raw[crop] < camera.cfg.max_distance)
    torch.testing.assert_close(noisy[~mask], clean[~mask])
    counts = mask.sum((1, 2))
    i = counts.argmax()
    return int(counts[i]), [x[i].cpu().numpy().copy() for x in (raw, clean, mask, noisy)]


def plot_depth(sample, out, source):
    count, (raw, clean, mask, noisy) = sample
    assert not count or (noisy != clean).any()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), width_ratios=[64, 36, 36, 36], layout="constrained")
    for ax, data, name in zip(
        axes,
        [raw, clean, mask, noisy],
        ["Camera   64 × 36", "Crop   36 × 36", f"Robot   {count} pixels", "Policy input"],
        strict=True,
    ):
        if data is mask:
            ax.imshow(mask, cmap="gray", interpolation="nearest")
        else:
            im = ax.imshow(data, vmin=0.1, vmax=3, cmap="viridis", interpolation="nearest")
        ax.set_title(name)
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, label="Depth (m)", shrink=0.7)
    fig.suptitle(f"G1   /   Depth preprocessing   ·   {source}", fontsize=15)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def plot_support(env, out):
    from pxr import Usd

    cfg = env.cfg
    p = cfg.observations.feet_support_deficiency.feet_support_deficiency.params
    grid = [(np.arange(n) - (n - 1) / 2) * p["spacing"] for n in p["shape"]]
    x, y = np.meshgrid(*grid, indexing="ij")
    stage = Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.6), layout="constrained")
    for ax, foot in zip(axes[0], cfg.foot_body_names, strict=True):
        prim = stage.GetDefaultPrim().GetChild(foot).GetChild("collisions")
        inside = np.zeros_like(x, dtype=bool)
        for capsule in prim.GetChildren():
            if capsule.GetTypeName() != "Capsule":
                continue

            def attr(name, capsule=capsule):
                return capsule.GetAttribute(name).Get()

            center = np.array(attr("xformOp:translate")) - p["offset"]
            radius = attr("radius")
            half = attr("height") / 2
            u, v, w = attr("xformOp:orient").Transform((0, 0, 1))
            assert attr("axis") == "Z" and np.isclose(w, 0) and np.isclose(center[2], radius)
            dx, dy = x - center[0], y - center[1]
            along = np.maximum(abs(dx * u + dy * v) - half, 0)
            inside |= along**2 + (dy * u - dx * v) ** 2 <= radius**2
            a = np.linspace(-np.pi / 2, np.pi / 2, 60)
            length = np.r_[half + radius * np.cos(a), -half - radius * np.cos(a)]
            width = radius * np.r_[np.sin(a), -np.sin(a)]
            ax.fill(center[0] + length * u - width * v, center[1] + length * v + width * u, color="#bdcbdc", alpha=0.65)
        assert inside.any()
        ax.scatter(x, y, c=np.where(inside, "#00786d", "#ce5726").flatten(), s=23)
        ax.set_title(f"{foot.split('_')[0].title()} foot   /   {inside.sum()} of {x.size} inside USD capsules")
    terrain = env.scene.terrain
    for ax, name in zip(axes[1], ["stairs_down", "gap"], strict=True):
        col = terrain.column_names.index(name)
        origin = terrain.terrain_origins[-1, col]
        xy = torch.tensor(np.stack([x, y], -1), device=env.device, dtype=origin.dtype) + origin[:2]
        # Locate first drop from the actual raster on the hardest tile.
        line = torch.arange(0, 4, 0.005, device=env.device)
        h, _, _ = terrain.height_map.query(origin[:2] + torch.stack((line, torch.zeros_like(line)), 1))
        xy[..., 0] += line[torch.where(h < origin[2] - 0.02)[0][0]]
        heights, valid, gap = terrain.height_map.query(xy)
        supported = valid & ~gap & (origin[2] - heights < p["height_tolerance"])
        assert supported.any() and not supported.all() and bool(gap.any()) == (name == "gap")
        ax.axvspan(0, 0.127, color="#fce7da")
        ax.scatter(x, y, c=np.where(supported.cpu(), "#00786d", "#ce5726").flatten(), s=28)
        ax.set_title(
            f"{name}   /   missing {1 - supported.float().mean().item():.0%}   ·   gap cells {gap.sum().item()}"
        )
    for ax, name in zip(axes[2], ["flat", "slope_up"], strict=True):
        origin = terrain.terrain_origins[-1, terrain.column_names.index(name)]
        center = origin[:2] + origin.new_tensor([1.5, 0])
        xy = origin.new_tensor(np.stack([x, y], -1)) + center
        height, valid, gap = terrain.height_map.query(xy)
        z = terrain.height_map.query(center)[0]
        supported = valid & ~gap & (z - height < p["height_tolerance"])
        assert bool(supported.all()) == (name == "flat")
        ax.scatter(x, y, c=np.where(supported.cpu(), "#00786d", "#ce5726").flatten(), s=28)
        ax.set_title(f"{name}   /   raw missing {1 - supported.float().mean().item():.0%}")
    for ax in axes.flat:
        ax.set(aspect="equal", xlim=(-0.13, 0.13), ylim=(-0.065, 0.065), xlabel="Forward (m)", ylabel="Lateral (m)")
    fig.suptitle("G1   /   Sole grid   ·   capsule coverage above, terrain probes below", fontsize=15)
    fig.savefig(out / "support.png", dpi=145)
    plt.close(fig)


def check_curriculum(env):
    terrain = env.scene.terrain
    robot = env.scene["robot"]
    cmd = env.command_manager.get_term("base_velocity")
    ids = torch.tensor(
        [terrain.column_names.index(n) for n in ("slope_up", "slope_down")], device=env.device, dtype=torch.int32
    )
    assert (terrain.terrain_types[ids] == ids).all()
    terrain.terrain_levels[ids] = 0
    terrain.env_origins[ids] = terrain.terrain_origins[0, ids]
    env.reset()
    zero = torch.zeros_like(env.action_manager.action)
    cmd.forward_velocity_w[ids] = zero.new_tensor([1.0, -1.0])
    cmd.is_standing_env[ids] = False
    cmd._update_command(ids)
    assert (cmd.vel_command_b[ids, 0] * cmd.forward_velocity_w[ids] > 0).all()
    pose = robot.data.root_link_pose_w.torch[ids].clone()
    pose[:, 0] += cmd.forward_velocity_w[ids] * 3.2
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    _, _, failed, timeout, _ = env.step(zero)
    assert timeout[ids].all() and not failed[ids].any() and (terrain.terrain_levels[ids] == 1).all()
    assert env.termination_manager.get_term("terrain_complete")[ids].all()
    pose = robot.data.root_link_pose_w.torch[ids].clone()
    pose[:, 1] += 2.2
    cmd.is_standing_env[ids] = False
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    _, _, failed, timeout, _ = env.step(zero)
    assert failed[ids].all() and not timeout[ids].any() and (terrain.terrain_levels[ids] == 0).all()
    print("Curriculum: forward and reverse completion 0 -> 1, lateral failure 1 -> 0")


def check_labels(labels, next_labels, dones):
    target, valid = foothold_labels(labels, next_labels, dones[..., None])
    contact = labels[..., 13:] > 0.5
    next_contact = next_labels[..., 13:] > 0.5
    hits = ~contact & next_contact & ~dones[..., None]
    assert hits.any() and dones.any() and not valid[dones].any()
    # Independently search forward for the first eligible touchdown in the same episode.
    for t in range(len(dones)):
        alive = dones[t:].int().cumsum(0) == 0
        events = hits[t:] & alive[..., None]
        assert torch.equal(events.any(0), valid[t])
        rows, feet = valid[t].nonzero(as_tuple=True)
        when = events.int().argmax(0)[rows, feet] + t
        future = next_labels[when, rows, 7:13].unflatten(-1, (2, 3))
        future = future[torch.arange(len(rows), device=rows.device), feet]
        local = quat_apply_inverse(labels[t, rows, 3:7], future - labels[t, rows, :3])
        torch.testing.assert_close(target[t, rows, feet], local[:, :2], atol=2e-5, rtol=1e-5)
    print("Touchdowns by foot", hits.sum((0, 1)).tolist(), "valid targets", valid.sum().item())


def audit(env, out):
    obs, _ = env.reset()
    cfg = env.cfg
    robot = env.scene["robot"]
    terrain = env.scene.terrain
    plot_support(env, out)
    camera = env.scene["depth_camera"]
    mount = wp.to_torch(camera._offset_pos_wp)
    assert (mount - mount.new_tensor(camera.cfg.offset.pos)).abs().max() <= 0.01001
    rotation = wp.to_torch(camera._offset_quat_wp)
    forward = quat_apply(rotation, rotation.new_tensor([1.0, 0.0, 0.0]))
    pitch = torch.rad2deg(torch.asin(-forward[:, 2]))
    assert (pitch - 47.6).abs().max() < 1.01
    torso = robot.body_names.index("torso_link")
    assert camera.cfg.prim_path.endswith("/torso_link")
    print("Camera pitch", pitch.min().item(), pitch.max().item())
    params = cfg.observations.feet_support_deficiency.feet_support_deficiency.params
    grid = (
        torch.cartesian_prod(
            *(torch.arange(n, device=env.device) - (n - 1) / 2 for n in params["shape"]),
            torch.zeros(1, device=env.device),
        )
        * params["spacing"]
    )
    assert set(obs["amp_terrain"].flatten().tolist()) == set(range(len(terrain.column_names)))
    feature = AMPFeature(
        dict(joints_names=cfg.joint_names, body_names=cfg.amp_body_names, anchor_name=cfg.root_body_name),
        robot.joint_names,
        robot.body_names,
    )
    wrist = AMPFeature(
        dict(joints_names=["right_wrist_roll_joint", "left_wrist_roll_joint"]), robot.joint_names, robot.body_names
    )
    joints = [robot.joint_names.index(n) for n in cfg.joint_names]
    feet = [robot.body_names.index(n) for n in cfg.foot_body_names]
    best = (-1, None)
    labels = []
    next_labels = []
    dones = []
    rewards = []
    for step in range(100):
        if step == 25:
            env.episode_length_buf[0] = env.max_episode_length - 1
        labels.append(obs["foothold_label"].clone())
        obs, reward, failed, timeout, extras = env.step(0.25 * torch.randn_like(env.action_manager.action))
        done = failed | timeout
        dones.append(done)
        label = obs["foothold_label"]
        next_label = label.clone()
        if done.any():
            next_label[done] = extras["final_obs"]["foothold_label"][done]
        next_labels.append(next_label)
        data = robot.data
        sole = data.body_link_pos_w.torch[:, feet] + quat_apply(
            data.body_link_quat_w.torch[:, feet], label.new_tensor(cfg.sole_offset)
        )
        torch.testing.assert_close(label[:, 7:13], sole.flatten(1))
        torch.testing.assert_close(label[:, :7], data.root_link_pose_w.torch)
        torch.testing.assert_close(label[:, 13:], obs["foothold"][:, 87:89])
        points = sole[:, :, None] + quat_apply_yaw(data.body_link_quat_w.torch[:, feet, None], grid)
        h, valid, gap = terrain.height_map.query(points[..., :2])
        missing = ~valid | gap | (sole[:, :, 2:3] - h >= params["height_tolerance"])
        torch.testing.assert_close(obs["feet_support_deficiency"], missing.float().mean(-1))
        amp = feature(obs["amp"])
        assert amp.isfinite().all()
        torch.testing.assert_close(amp[:, 46:85], obs["critic_style"][:, 23:62], atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(amp[:, :23], data.joint_pos.torch[:, joints])
        torch.testing.assert_close(amp[:, 23:46], data.joint_vel.torch[:, joints])
        torch.testing.assert_close(wrist(obs["amp"]), amp[:, [17, 22, 40, 45]])
        torch.testing.assert_close(obs["amp_terrain"][:, 0], terrain.terrain_types)
        expected = data.body_link_pos_w.torch[:, torso] + quat_apply(data.body_link_quat_w.torch[:, torso], mount)
        torch.testing.assert_close(camera.data.pos_w.torch, expected, atol=2e-5, rtol=0)
        sample = depth_sample(env, obs)
        if sample[0] > best[0]:
            best = sample
        weighted = env.reward_manager._step_reward.clone() * env.step_dt
        torch.testing.assert_close(weighted.sum(1), reward, atol=2e-6, rtol=1e-5)
        rewards.append(weighted)
    print("AMP", obs["amp"].shape, amp.shape, "columns", terrain.column_names)
    print("Maximum random-action occlusion", best[0])
    plot_depth(best, out / "depth.png", "random actions")

    check_labels(torch.stack(labels), torch.stack(next_labels), torch.stack(dones))
    terms = torch.cat(rewards)
    assert terms.isfinite().all()
    stats = torch.stack(
        [terms.mean(0), terms.abs().mean(0), terms.amin(0), terms.amax(0), (terms != 0).float().mean(0)], 1
    )
    with (out / "rewards.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["term", "mean", "mean_abs", "min", "max", "active_fraction"])
        for name, row in zip(env.reward_manager.active_terms, stats.tolist(), strict=True):
            writer.writerow([name, *row])
    check_curriculum(env)

    # Force a visible arm independently of the random-action rollout.
    env.reset()
    pose = robot.data.default_joint_pos.torch.clone()
    pose[:, robot.joint_names.index("right_shoulder_pitch_joint")] = torch.linspace(
        -1.6, -0.55, env.num_envs, device=env.device
    )
    pose[:, robot.joint_names.index("right_shoulder_roll_joint")] = 0.2
    pose[:, robot.joint_names.index("right_elbow_joint")] = 1.0
    robot.write_joint_position_to_sim_index(position=pose)
    env.sim.forward()
    camera.reset()
    sample = depth_sample(env, {"depth": env.observation_manager.compute_group("depth")})
    print("Raised arm occlusion", sample[0])
    assert sample[0] > 0
    plot_depth(sample, out / "depth_arm.png", "raised arm probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("logs/ssr/audit"))
    add_launcher_args(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = cfg.scene.terrain.terrain_generator.num_cols
    cfg.sim.physics = cfg.sim.physics.newton_mjwarp
    cfg.seed = 42
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            audit(env.unwrapped, args.output)
            print("Passed SSR task audit", args.output)
        finally:
            env.close()


if __name__ == "__main__":
    main()
