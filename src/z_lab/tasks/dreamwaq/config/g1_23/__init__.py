import gymnasium as gym

from . import agents

gym.register(
    id="ZLab-DreamWaQ-Unitree-G1-23DOF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dreamwaq_env_cfg:UnitreeG123DreamWaQEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1_23DreamWaQPPORunnerCfg",
    },
)

gym.register(
    id="ZLab-DreamWaQ-Unitree-G1-23DOF-PPO",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dreamwaq_env_cfg:UnitreeG123HistoryPPOEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1_23HistoryPPORunnerCfg",
    },
)
