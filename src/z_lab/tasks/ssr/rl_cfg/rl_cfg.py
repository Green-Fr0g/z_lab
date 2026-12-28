"""Shared SSR training configuration for RSL-RL's on-policy runner."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from z_lab.tasks.amp.rl_cfg import RslRlAMPFeatureCfg


@configclass
class RslRlSSRActorCfg:
    """Action distribution for the recurrent SSR policy."""

    class_name: str = "ssr.models:SSRPolicy"
    distribution_cfg: RslRlMLPModelCfg.GaussianDistributionCfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0)


@configclass
class RslRlSSRPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO, representation learning, foothold prediction and terrain-routed AMP."""

    class_name: str = "ssr.algorithms:SSRPPO"

    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 5.0e-4
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    entropy_coef: float = 0.005
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2

    advantage_weights: tuple[float, float, float] = (1.0, 0.25, 0.2)
    representation_learning_rate: float = 5.0e-4
    foothold_learning_rate: float = 5.0e-4

    amp_motion_files: dict[str, str] = MISSING
    """One expert motion directory per discriminator, with IDs assigned in dictionary order."""
    terrain_discriminator_ids: dict[str, int] = MISSING
    feature: RslRlAMPFeatureCfg = MISSING
    amp_replay_buffer_size: int = 100_000
    amp_num_frames: int = 5
    amp_frame_stride: int = 1
    amp_exclude_motion_names: tuple[str, ...] = ()
    amp_discr_hidden_dims: tuple[int, ...] = (512, 256, 128)
    amp_mini_batch_size: int = 256
    amp_gradient_penalty_coef: float = 20.0
    amp_trunk_weight_decay: float = 1.0e-4
    amp_head_weight_decay: float = 1.0e-4
    amp_min_std: float = 0.2

    use_data_augmentation: bool = True
    use_mirror_loss: bool = True
    mirror_loss_coeff: float = 1.0


@configclass
class RslRlSSRRunnerCfg(RslRlOnPolicyRunnerCfg):
    """Runner configuration shared by SSR traversability tasks."""

    num_steps_per_env: int = 24
    init_at_random_ep_len: bool = False
    obs_groups: dict[str, list[str]] = {
        "actor": ["policy", "depth"],
        "critic_task": ["critic_task"],
        "critic_foothold": ["critic_foothold"],
        "critic_style": ["critic_style"],
    }
    actor: RslRlSSRActorCfg = RslRlSSRActorCfg()
    critic: RslRlMLPModelCfg = RslRlMLPModelCfg(
        class_name="ssr.models:MultiCritic", hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False
    )
    algorithm: RslRlSSRPpoAlgorithmCfg = MISSING
