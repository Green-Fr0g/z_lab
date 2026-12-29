"""Tests for the project's task registrations."""

import gymnasium as gym

from isaaclab_tasks.utils import load_cfg_from_registry

import z_lab.tasks  # noqa: F401


def test_task_registrations():
    expected = {
        "ZLab-Velocity-Unitree-G1": "UnitreeG1VelocityEnvCfg",
        "ZLab-Velocity-Unitree-G1-23DOF": "UnitreeG123VelocityEnvCfg",
        "ZLab-Velocity-DR02": "DR02VelocityEnvCfg",
        "ZLab-DreamWaQ-Unitree-G1": "UnitreeG1DreamWaQEnvCfg",
        "ZLab-DreamWaQ-Unitree-G1-23DOF": "UnitreeG123DreamWaQEnvCfg",
        "ZLab-DreamWaQ-Unitree-G1-23DOF-PPO": "UnitreeG123HistoryPPOEnvCfg",
        "ZLab-DreamWaQ-DR02": "DR02DreamWaQEnvCfg",
        "ZLab-AMP-Unitree-G1-23DOF": "UnitreeG123AmpEnvCfg",
        "ZLab-AMP-Unitree-G1": "UnitreeG1AmpEnvCfg",
        "ZLab-AMP-DR02": "DR02AmpEnvCfg",
        "ZLab-Mimic-Unitree-G1": "G1MimicEnvCfg",
        "ZLab-Mimic-Unitree-G1-23DOF": "G1_23DOFMimicEnvCfg",
        "ZLab-Mimic-DR02": "DR02MimicEnvCfg",
        "ZLab-Mimic-Unitree-G1-Wo-State-Estimation": "G1MimicWoStateEstimationEnvCfg",
        "ZLab-Mimic-Unitree-G1-23DOF-Wo-State-Estimation": "G1_23DOFMimicWoStateEstimationEnvCfg",
        "ZLab-Mimic-DR02-Wo-State-Estimation": "DR02MimicWoStateEstimationEnvCfg",
    }
    for task_id, class_name in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        assert spec.kwargs["env_cfg_entry_point"].endswith(f":{class_name}")

    amp_spec = gym.spec("ZLab-AMP-Unitree-G1-23DOF")
    assert amp_spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":G1_23DOFAMPRunnerCfg")

    assert gym.spec("ZLab-AMP-Unitree-G1").kwargs["rsl_rl_cfg_entry_point"].endswith(":G1AMPRunnerCfg")
    assert gym.spec("ZLab-AMP-DR02").kwargs["rsl_rl_cfg_entry_point"].endswith(":DR02AMPRunnerCfg")

    mimic_specs = {
        "ZLab-Mimic-Unitree-G1": "G1MimicPPORunnerCfg",
        "ZLab-Mimic-Unitree-G1-23DOF": "G1_23DOFMimicPPORunnerCfg",
        "ZLab-Mimic-DR02": "DR02MimicPPORunnerCfg",
        "ZLab-Mimic-Unitree-G1-Wo-State-Estimation": "G1MimicWoStateEstimationPPORunnerCfg",
        "ZLab-Mimic-Unitree-G1-23DOF-Wo-State-Estimation": "G1_23DOFMimicWoStateEstimationPPORunnerCfg",
        "ZLab-Mimic-DR02-Wo-State-Estimation": "DR02MimicWoStateEstimationPPORunnerCfg",
    }
    for task_id, class_name in mimic_specs.items():
        assert gym.spec(task_id).kwargs["rsl_rl_cfg_entry_point"].endswith(f":{class_name}")


def test_supermimic_tasks_load_distinct_state_observations():
    gen = load_cfg_from_registry("ZLab-SuperMimic-GenCoord-G1", "env_cfg_entry_point")
    maxcoord = load_cfg_from_registry("ZLab-SuperMimic-MaxCoord-G1", "env_cfg_entry_point")

    assert gen.observations.full_state.state.func != maxcoord.observations.full_state.state.func
