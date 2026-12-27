"""Mixture-of-experts actor for SSR."""

from rsl_rl.models.moe_model import MoEModel


class MoEActor(MoEModel):
    """Map compact actor observations to joint actions.

    Select vector groups in the order of current proprioception, estimated base
    velocity, and encoder latents. The caller provides these groups and the
    action dimension. A distribution configuration enables stochastic actions.
    """
