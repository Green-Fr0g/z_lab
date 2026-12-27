"""SSR joint targets with latency measured in control steps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """Keep policy actions intact and delay only the targets sent to the drives."""

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        low, high = cfg.delay_range
        if not 0 <= low <= high:
            raise ValueError("Expected 0 <= minimum delay <= maximum delay.")
        self.delay = DelayBuffer(high, self.num_envs, self.device, min_lag=low, hold_prob=1.0)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        # Hold the nominal pose until the first target of this episode arrives.
        delayed = self.delay.compute(self.processed_actions)
        ready = self.delay.num_pushes > self.delay.time_lags
        self._processed_actions = torch.where(ready[:, None], delayed, self._offset)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        self.delay.reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_range: tuple[int, int] = (0, 2)
