"""Check DreamWaQ training and deployment through the registered runner config."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.algorithms import DreamWaQPPO
from rsl_rl.models import DreamWaQVAE
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import DreamWaQStorage
from tensordict import TensorDict

from isaaclab.managers import SceneEntityCfg

from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import load_cfg_from_registry

from z_lab.tasks.dreamwaq import mdp


def test_dreamwaq_update_and_blind_export(tmp_path):
    runner_cfg = load_cfg_from_registry("ZLab-DreamWaQ-Unitree-G1", "rsl_rl_cfg_entry_point")
    cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, check_rsl_rl_version()).to_dict()
    cfg.update(num_steps_per_env=3)
    assert cfg["encoder"]["learning_rate"] == cfg["algorithm"]["learning_rate"] == 1e-3
    cfg["encoder"]["learning_rate"] = 5e-4
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    obs = TensorDict(
        {"policy": torch.randn(4, 96), "decoder_velocity": torch.randn(4, 3), "critic": torch.randn(4, 276)}, [4]
    )
    env = SimpleNamespace(num_envs=4, num_actions=29, cfg={}, get_observations=lambda: obs)
    runner = OnPolicyRunner(env, cfg, device="cpu")
    alg = runner.alg
    initial = [next(module.parameters()).detach().clone() for module in (alg.actor, alg.critic, alg.encoder)]
    with torch.inference_mode():
        for step in range(3):
            alg.act(obs)
            done = torch.full((4,), step == 2)
            alg.process_env_step(obs, torch.tensor([1.0, 1.0, 3.0, 3.0]), done, {})
        alg.compute_returns(obs)
        # PPO must evaluate the same inputs even though the estimator samples random context.
        rollout = alg.storage.observations.flatten(0, 1)
        alg.actor(rollout, stochastic_output=True)
        log_prob = alg.actor.get_output_log_prob(alg.storage.actions.flatten(0, 1))
        torch.testing.assert_close(log_prob.flatten(), alg.storage.actions_log_prob.flatten())
    losses = alg.update()
    assert alg.encoder_optimizer.param_groups[0]["lr"] == 5e-4
    assert alg.encoder.obs_normalizer.count.item() == 12
    assert losses["velocity_mean_mse"] >= 0
    assert losses["latent_mean_std"] >= 0
    assert losses["boot_probability"] == pytest.approx(3 / 50)
    assert losses["autoencoder"] == pytest.approx(sum(losses[k] for k in ("velocity", "reconstruction", "context_kl")))
    for module, before in zip((alg.actor, alg.critic, alg.encoder), initial, strict=True):
        assert not torch.equal(next(module.parameters()), before)

    checkpoint = str(tmp_path / "model.pt")
    runner.save(checkpoint)
    policy = runner.get_inference_policy()
    blind = obs.select("policy")
    expected = policy(blind)
    restored = OnPolicyRunner(env, cfg, device="cpu")
    restored.load(checkpoint)
    torch.testing.assert_close(restored.get_inference_policy()(blind), expected)
    history = blind["policy"][:, None].expand(-1, 5, -1)
    context = torch.jit.script(alg.encoder.as_jit())(history)
    actor = torch.jit.script(policy.as_jit())
    torch.testing.assert_close(actor(torch.cat((blind["policy"], context), dim=-1)), expected)


def test_encoder_includes_current_frame_and_clears_only_reset_rows():
    runner_cfg = load_cfg_from_registry("ZLab-DreamWaQ-Unitree-G1", "rsl_rl_cfg_entry_point")
    cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, check_rsl_rl_version()).to_dict()
    cfg["encoder"].update(frame=3, strike=2)
    obs = TensorDict(
        {"policy": torch.zeros(2, 1), "decoder_velocity": torch.zeros(2, 3), "critic": torch.zeros(2, 1)}, [2]
    )
    env = SimpleNamespace(num_envs=2, num_actions=1, cfg={}, get_observations=lambda: obs)
    runner = OnPolicyRunner(env, cfg, device="cpu")
    policy = runner.get_inference_policy()
    for step in range(5):
        obs["policy"].fill_(step)
        policy(obs.select("policy"))
    policy.reset(torch.tensor([True, False]))
    obs["policy"].fill_(5)
    actions = policy(obs.select("policy"))
    history = torch.tensor([[[5.0], [5.0], [5.0]], [[5.0], [3.0], [1.0]]])
    context = runner.alg.encoder.as_jit()(history)
    torch.testing.assert_close(actions, policy.as_jit()(torch.cat((obs["policy"], context), dim=-1)))


def test_local_ground_height_on_stairs():
    def scanner(*heights):
        hits = torch.zeros(1, len(heights), 3)
        hits[0, :, 2] = torch.tensor(heights)
        return SimpleNamespace(data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits)))

    scene = {
        "robot": SimpleNamespace(
            data=SimpleNamespace(
                root_link_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, -0.3]])),
                body_link_pos_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, -0.7], [0.0, 0.0, -1.02]]])),
                body_link_quat_w=SimpleNamespace(torch=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 2, 4)),
            )
        ),
        "height_scanner": scanner(-1.0, -1.0, -1.0),
        "left_foot_scanner": scanner(-0.8, -1.0, float("inf")),
        "right_foot_scanner": scanner(-1.2, -1.4, -1.3),
    }
    env = SimpleNamespace(scene=scene)
    sensor_names = ("left_foot_scanner", "right_foot_scanner")
    args = (env, SceneEntityCfg("robot"), (0.0, 0.0, -0.04), sensor_names)
    torch.testing.assert_close(mdp.foot_height(*args), torch.tensor([[0.06, 0.14]]))
    torch.testing.assert_close(
        mdp.terrain_scan(env, ("height_scanner", *sensor_names)),
        torch.tensor([[0.2, 0.2, 0.2, 0.0, 0.2, -1.0, 0.4, 0.6, 0.5]]),
    )
    assert not mdp.low_base(env, ("height_scanner",), 0.2).item()
    scene["height_scanner"].data.ray_hits_w.torch[0, 1, 2] = -0.4
    assert mdp.low_base(env, ("height_scanner",), 0.2).item()
    torch.testing.assert_close(mdp.foot_height(*args), torch.tensor([[0.06, 0.14]]))


@pytest.mark.parametrize("robot", ["Unitree-G1", "Unitree-G1-23DOF", "DR02"])
def test_terrain_curriculum_matches_training_and_play(robot):
    cfg = load_cfg_from_registry(f"ZLab-DreamWaQ-{robot}", "env_cfg_entry_point")
    assert cfg.curriculum.terrain_levels is not None
    assert cfg.scene.terrain.terrain_generator.curriculum is True

    cfg.play_mode()
    assert cfg.curriculum.terrain_levels is None
    assert cfg.scene.terrain.terrain_generator.curriculum is False


@pytest.mark.parametrize("normalize", [True, False])
def test_encoder_targets_and_metrics(normalize):
    encoder = DreamWaQVAE(2, 2, 2, [4], obs_normalization=normalize)
    history = torch.tensor([[[10.0, 20.0], [6.0, 12.0]], [[8.0, 14.0], [4.0, 10.0]]])
    encoder.update_normalization(history)
    target = torch.tensor([[9.0, 12.0], [7.0, 18.0]])
    velocity = torch.ones(2, 3)
    batch = DreamWaQStorage.Batch(history, velocity, target)
    with torch.no_grad():
        for parameter in encoder.decoder.parameters():
            parameter.zero_()
    mean, _ = encoder.encode(history)
    losses, metrics = encoder.compute_losses(batch)
    torch.testing.assert_close(losses["reconstruction"], encoder.obs_normalizer(target).square().mean())
    torch.testing.assert_close(metrics["velocity_mean_mse"], (mean[:, :3] - velocity).square().mean())
    torch.testing.assert_close(metrics["latent_mean_std"], (mean[0, 3:] - mean[1, 3:]).abs().mean() / 2)
    assert all(not value.requires_grad for value in metrics.values())
    if normalize:
        assert encoder.obs_normalizer.count.item() == 4
    _, single = encoder.compute_losses(DreamWaQStorage.Batch(history[:1], velocity[:1], target[:1]))
    assert single["latent_mean_std"].item() == 0


@pytest.mark.parametrize("robot", ["Unitree-G1", "Unitree-G1-23DOF", "DR02"])
def test_dreamwaq_training_defaults(robot):
    task = f"ZLab-DreamWaQ-{robot}"
    env = load_cfg_from_registry(task, "env_cfg_entry_point")
    runner = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    assert env.rewards.action_rate_l2.weight == -0.01
    assert runner.actor.distribution_cfg.init_std == 0.5
    assert runner.encoder.beta == 0.01


def test_adaboot_limits_short_or_unsuccessful_episodes():
    alg = SimpleNamespace(
        last_returns=torch.zeros(8),
        last_lengths=torch.zeros(8),
        is_multi_gpu=False,
        bootstrap_min_coverage=0.5,
        bootstrap_ramp_steps=50,
        boot_probability=torch.tensor(0.0),
    )
    alg.last_returns[:3] = 1
    alg.last_lengths[:3] = 100
    DreamWaQPPO._update_boot_probability(alg)
    assert alg.boot_probability.item() == 0
    alg.last_returns[3] = 1
    alg.last_lengths[3] = 100
    DreamWaQPPO._update_boot_probability(alg)
    assert alg.boot_probability.item() == 1
    alg.last_returns[:2] = 3
    DreamWaQPPO._update_boot_probability(alg)
    assert alg.boot_probability.item() == pytest.approx(1 - torch.tanh(torch.tensor(0.5)).item())
    alg.last_lengths[:4] = 5
    DreamWaQPPO._update_boot_probability(alg)
    assert alg.boot_probability.item() == pytest.approx(0.1)
    for reward in (-1, 0):
        alg.last_returns[:4] = reward
        DreamWaQPPO._update_boot_probability(alg)
        assert alg.boot_probability.item() == 0
