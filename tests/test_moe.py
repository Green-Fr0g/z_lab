"""MoE aggregation and integration with RSL-RL models and PPO."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models.moe_model import MoEModel
from rsl_rl.modules.moe import MoE
from tensordict import TensorDict


def test_moe_mixes_expert_axis():
    model = MoE(7, (2, 3), (8,), num_experts=2, gate_hidden_dims=(4,))
    x = torch.randn(3, 5, 7)
    with torch.no_grad():
        model.gate[-1].weight.zero_()
        model.gate[-1].bias.copy_(torch.tensor([0.25, 0.75]).log())
    expected = 0.25 * model.experts[0](x) + 0.75 * model.experts[1](x)
    torch.testing.assert_close(model(x), expected)
    with pytest.raises(ValueError):
        MoE(7, 3, (8,), num_experts=0)


@pytest.mark.parametrize(
    "distribution", ["GaussianDistribution", "HeteroscedasticGaussianDistribution", "BetaDistribution"]
)
def test_moe_distribution_and_export(distribution):
    obs = TensorDict({"policy": torch.randn(6, 7), "context": torch.randn(6, 4)}, [6])
    model = MoEModel(
        obs,
        {"actor": ["policy", "context"]},
        "actor",
        3,
        hidden_dims=(16,),
        obs_normalization=True,
        distribution_cfg={"class_name": f"rsl_rl.modules:{distribution}"},
    )
    model.update_normalization(obs)
    model.eval()
    sample = model(obs, stochastic_output=True)
    assert sample.shape == (6, 3)
    assert torch.isfinite(model.get_output_log_prob(sample)).all()
    inputs = torch.cat([obs["policy"], obs["context"]], -1)
    torch.testing.assert_close(torch.jit.script(model.as_jit())(inputs), model(obs))
    torch.testing.assert_close(model.as_onnx(False)(inputs), model(obs))


def test_moe_ppo_update():
    obs = TensorDict({"policy": torch.randn(8, 11)}, [8])
    cfg = {
        "algorithm": {"class_name": "rsl_rl.algorithms:PPO", "num_learning_epochs": 1, "num_mini_batches": 1},
        "actor": {
            "class_name": "rsl_rl.models.moe_model:MoEModel",
            "num_experts": 3,
            "hidden_dims": [16],
            "gate_hidden_dims": [8],
            "distribution_cfg": {"class_name": "rsl_rl.modules:GaussianDistribution"},
        },
        "critic": {"class_name": "rsl_rl.models:MLPModel", "hidden_dims": [16]},
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "num_steps_per_env": 2,
        "multi_gpu": None,
    }
    env = SimpleNamespace(num_actions=4, num_envs=8)
    alg = PPO.construct_algorithm(obs, env, cfg, "cpu")
    networks = [alg.actor.mlp.gate, *alg.actor.mlp.experts]
    before = [net[0].weight.detach().clone() for net in networks]
    with torch.inference_mode():
        for _ in range(2):
            assert alg.act(obs).shape == (8, 4)
            obs = TensorDict({"policy": torch.randn(8, 11)}, [8])
            alg.process_env_step(obs, torch.randn(8), torch.zeros(8, dtype=torch.bool), {})
        alg.compute_returns(obs)
    alg.update()
    for old, net in zip(before, networks, strict=True):
        assert not torch.equal(old, net[0].weight)
