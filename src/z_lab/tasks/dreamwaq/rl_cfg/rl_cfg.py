"""RSL-RL configurations for DreamWaQ."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg


@configclass
class RslRlDreamWaQEncoderCfg:
    """Configuration for the DreamWaQ variational autoencoder."""

    class_name: str = "rsl_rl.models.dreamwaq_vae:DreamWaQVAE"
    """The model class resolved by the DreamWaQ algorithm."""

    hidden_dims: list[int] = MISSING
    """Hidden layer widths of the encoder. The decoder uses the reverse order."""

    activation: str = MISSING
    """Activation function for the encoder and decoder hidden layers."""

    obs_normalization: bool = MISSING
    """Whether to normalize each observation frame and the reconstruction target."""

    latent_dim: int = MISSING
    """Dimension of the latent vector, excluding the three base velocity components."""

    beta: float = MISSING
    """Weight of the latent KL divergence in the autoencoder loss."""


@configclass
class RslRlDreamWaQPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Configuration for the DreamWaQ PPO algorithm."""

    class_name: str = "rsl_rl.algorithms.dreamwaq_ppo:DreamWaQPPO"
    """The algorithm class resolved by the runner."""
