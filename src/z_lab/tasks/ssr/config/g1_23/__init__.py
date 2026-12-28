"""SSR traversal on the Unitree G1 23-DOF asset."""

import gymnasium as gym

gym.register(
    id="ZLab-SSR-Unitree-G1-23DOF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ssr_env_cfg:UnitreeG123SSREnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ssr_cfg:G1_23DOFSSRRunnerCfg",
    },
)
