"""Training algorithms for SSR."""

from .foothold import build_foothold_guidance
from .ssr_ppo import SSRPPO

__all__ = ["SSRPPO", "build_foothold_guidance"]
