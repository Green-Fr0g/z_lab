from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from z_lab.tasks.dreamwaq.rl_cfg import (
    RslRlDreamWaQEncoderCfg,
    RslRlDreamWaQPpoAlgorithmCfg,
)


def _ppo_algorithm(algorithm_type: type[RslRlPpoAlgorithmCfg]) -> RslRlPpoAlgorithmCfg:
    return algorithm_type(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1_23HistoryPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 500
    experiment_name = "g1_23dof_dreamwaq_ppo"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )

    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )

    algorithm = _ppo_algorithm(RslRlPpoAlgorithmCfg)


@configclass
class G1_23DreamWaQPPORunnerCfg(G1_23HistoryPPORunnerCfg):
    experiment_name = "g1_23dof_dreamwaq"
    algorithm = _ppo_algorithm(RslRlDreamWaQPpoAlgorithmCfg)

    encoder = RslRlDreamWaQEncoderCfg(
        hidden_dims=[128, 64],
        activation="elu",
        obs_normalization=True,
        latent_dim=16,
        beta=0.01,
    )
