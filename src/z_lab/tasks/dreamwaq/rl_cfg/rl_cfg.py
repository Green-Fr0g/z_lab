"""DreamWaQ extensions to the Isaac Lab RSL-RL configuration."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg


@configclass
class RslRlDreamWaQEncoderCfg:
    """DreamWaQ encoder and history sampling configuration."""

    class_name: str = "rsl_rl.models.dreamwaq_vae:DreamWaQVAE"
    hidden_dims: list[int] = MISSING
    activation: str = MISSING
    obs_normalization: bool = MISSING

    frame: int = MISSING
    """Number of policy frames including the current frame."""

    strike: int = MISSING
    """Number of environment steps between adjacent history frames."""

    latent_dim: int = MISSING
    beta: float = MISSING
    learning_rate: float = 1e-3
    """Fixed learning rate for the encoder and decoder, independent of PPO scheduling."""


@configclass
class RslRlDreamWaQPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = "rsl_rl.algorithms.dreamwaq_ppo:DreamWaQPPO"
    adaptive_bootstrap: bool = True
    """Use episodic return variation to schedule estimated velocity during training."""
    bootstrap_min_coverage: float = 0.5
    """Fraction of environments with a completed return before updating AdaBoot."""
    bootstrap_ramp_steps: int = 50
    """Mean episode length in control steps at which the AdaBoot probability cap reaches one."""
    encoder_replay_buffer_size: int | None = None
    """Replay capacity in steps per environment. Defaults to two rollouts with room for at least one full sample."""
