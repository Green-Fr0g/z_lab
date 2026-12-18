"""Curriculum metrics for AMP recovery assistance."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def recovery_assist_force(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    event_name: str = "recovery_assist",
) -> float:
    """Log the assistance magnitude in N, updated every control step by its event term."""
    return env.event_manager.get_term_cfg(event_name).func.current_force
