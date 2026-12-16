"""平地速度命令课程，改编自 Z-MJ 和 MJLab（Apache-2.0）。

三种课程共用 CommandsCfg。在 locomotion_env_cfg.py 的 CurriculumCfg 中，
只启用一个 command_vel 配置，另外两个保持注释。

环境重置时按全局控制步更新采样范围。线速度单位为 m/s，角速度单位为 rad/s。
每次 PPO 迭代采集 24 步时，5000 次迭代对应 120000 个控制步。

公共速度命令配置

```python
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from z_lab.tasks.locomotion import mdp


@configclass
class CommandsCfg:
    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        rel_lateral_envs=0.10,
        rel_turning_envs=0.10,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-0.5, 0.5),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 3.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-0.7, 0.7),
        ),
    )
```

1. 线性课程（默认）

从 start_step 开始，在 during_steps 个控制步内从 ranges 线性过渡到 limit_ranges。

```python
@configclass
class CurriculumCfg:
    command_vel = CurrTerm(
        func=mdp.commands_vel_linear,
        params={
            "command_name": "base_velocity",
            "velocity_linear": {
                "start_step": 0,
                "during_steps": 5000 * 24,
            },
        },
    )
```

2. 阶梯课程

按 step 从小到大排列阶段。未指定的轴沿用上一阶段的范围。
阶段值直接生效，请将各轴范围设在 limit_ranges 内。

```python
@configclass
class CurriculumCfg:
    command_vel = CurrTerm(
        func=mdp.commands_vel_step,
        params={
            "command_name": "base_velocity",
            "velocity_stages": [
                {
                    "step": 0,
                    "lin_vel_x": (-1.0, 1.0),
                    "lin_vel_y": (-1.0, 1.0),
                    "ang_vel_z": (-0.5, 0.5),
                },
                {
                    "step": 2500 * 24,
                    "lin_vel_x": (-1.5, 2.0),
                    "lin_vel_y": (-1.0, 1.0),
                    "ang_vel_z": (-0.6, 0.6),
                },
                {
                    "step": 5000 * 24,
                    "lin_vel_x": (-2.0, 3.0),
                    "lin_vel_y": (-1.0, 1.0),
                    "ang_vel_z": (-0.7, 0.7),
                },
            ],
        },
    )
```

3. 奖励课程

分别检查 track_linear_velocity 和 track_angular_velocity。将本次重置环境的
平均回合累计奖励除以最大回合时长，若结果超过对应权重的 threshold_ratio 倍，
则将对应速度范围的上下界各向外扩展 delta，直到达到 limit_ranges。
每轮 PPO 采集 24 个控制步，50 轮共 1200 步。达到该间隔后，在首次环境重置时检查。

```python
@configclass
class CurriculumCfg:
    command_vel = CurrTerm(
        func=mdp.commands_vel_reward,
        params={
            "command_name": "base_velocity",
            "velocity_reward": {
                "threshold_ratio": 0.8,
                "delta": 0.1,
                "update_interval_steps": 50 * 24,
            },
        },
    )
```
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NotRequired, TypedDict

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import UniformLevelVelocityCommandCfg


class VelocityStage(TypedDict):
    step: int
    lin_vel_x: NotRequired[tuple[float, float] | None]
    lin_vel_y: NotRequired[tuple[float, float] | None]
    ang_vel_z: NotRequired[tuple[float, float] | None]


class VelocityLinear(TypedDict):
    start_step: int
    during_steps: int


class VelocityReward(TypedDict):
    threshold_ratio: float
    delta: float
    update_interval_steps: NotRequired[int | None]


def velocity_range_metrics(ranges: UniformLevelVelocityCommandCfg.Ranges) -> dict[str, float]:
    return {
        "lin_vel_x_min": ranges.lin_vel_x[0],
        "lin_vel_x_max": ranges.lin_vel_x[1],
        "lin_vel_y_min": ranges.lin_vel_y[0],
        "lin_vel_y_max": ranges.lin_vel_y[1],
        "ang_vel_z_min": ranges.ang_vel_z[0],
        "ang_vel_z_max": ranges.ang_vel_z[1],
    }


class commands_vel_step(ManagerTermBase):
    """Apply stages in order, retaining bounds omitted by later stages."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        steps = [stage["step"] for stage in cfg.params["velocity_stages"]]
        if steps != sorted(steps):
            raise ValueError("velocity_stages must be ordered by step")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        velocity_stages: list[VelocityStage],
    ) -> dict[str, float]:
        command = env.command_manager.get_term(command_name).cfg
        for stage in velocity_stages:
            if env.common_step_counter < stage["step"]:
                break
            lin_vel_x = stage.get("lin_vel_x")
            if lin_vel_x is not None:
                command.ranges.lin_vel_x = lin_vel_x
            lin_vel_y = stage.get("lin_vel_y")
            if lin_vel_y is not None:
                command.ranges.lin_vel_y = lin_vel_y
            ang_vel_z = stage.get("ang_vel_z")
            if ang_vel_z is not None:
                command.ranges.ang_vel_z = ang_vel_z

        return velocity_range_metrics(command.ranges)


class commands_vel_linear(ManagerTermBase):
    """Interpolate from the original command ranges using global control steps."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.initial_ranges = env.command_manager.get_term(cfg.params["command_name"]).cfg.ranges.copy()
        if cfg.params["velocity_linear"]["during_steps"] <= 0:
            raise ValueError("during_steps must be positive")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        velocity_linear: VelocityLinear,
    ) -> dict[str, float]:
        command = env.command_manager.get_term(command_name).cfg
        elapsed = env.common_step_counter - velocity_linear["start_step"]
        progress = min(max(elapsed / velocity_linear["during_steps"], 0.0), 1.0)

        initial = self.initial_ranges.lin_vel_x
        limits = command.limit_ranges.lin_vel_x
        command.ranges.lin_vel_x = (
            initial[0] + progress * (limits[0] - initial[0]),
            initial[1] + progress * (limits[1] - initial[1]),
        )

        initial = self.initial_ranges.lin_vel_y
        limits = command.limit_ranges.lin_vel_y
        command.ranges.lin_vel_y = (
            initial[0] + progress * (limits[0] - initial[0]),
            initial[1] + progress * (limits[1] - initial[1]),
        )

        initial = self.initial_ranges.ang_vel_z
        limits = command.limit_ranges.ang_vel_z
        command.ranges.ang_vel_z = (
            initial[0] + progress * (limits[0] - initial[0]),
            initial[1] + progress * (limits[1] - initial[1]),
        )

        return {"progress": progress, **velocity_range_metrics(command.ranges)}


class commands_vel_reward(ManagerTermBase):
    """Expand linear and yaw ranges independently when tracking improves."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.last_reward_check_step = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        velocity_reward: VelocityReward,
    ) -> dict[str, float]:
        command = env.command_manager.get_term(command_name).cfg
        interval = velocity_reward.get("update_interval_steps") or env.max_episode_length
        if env.common_step_counter - self.last_reward_check_step < interval:
            return velocity_range_metrics(command.ranges)

        self.last_reward_check_step = env.common_step_counter
        delta = velocity_reward["delta"]
        threshold_ratio = velocity_reward["threshold_ratio"]

        weight = env.reward_manager.get_term_cfg("track_linear_velocity").weight
        reward = env.reward_manager._episode_sums["track_linear_velocity"][env_ids].mean() / env.max_episode_length_s
        if reward > weight * threshold_ratio:
            low, high = command.ranges.lin_vel_x
            limit_low, limit_high = command.limit_ranges.lin_vel_x
            command.ranges.lin_vel_x = (max(low - delta, limit_low), min(high + delta, limit_high))

            low, high = command.ranges.lin_vel_y
            limit_low, limit_high = command.limit_ranges.lin_vel_y
            command.ranges.lin_vel_y = (max(low - delta, limit_low), min(high + delta, limit_high))

        weight = env.reward_manager.get_term_cfg("track_angular_velocity").weight
        reward = env.reward_manager._episode_sums["track_angular_velocity"][env_ids].mean() / env.max_episode_length_s
        if reward > weight * threshold_ratio:
            low, high = command.ranges.ang_vel_z
            limit_low, limit_high = command.limit_ranges.ang_vel_z
            command.ranges.ang_vel_z = (max(low - delta, limit_low), min(high + delta, limit_high))

        return velocity_range_metrics(command.ranges)
