"""Check DreamWaQ training and deployment through the registered runner config."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.models import DreamWaQVAE
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from isaaclab.managers import RewardTermCfg, SceneEntityCfg

from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import load_cfg_from_registry

from z_lab.assets.robots.dr02 import DR02_ACTION_SCALE
from z_lab.assets.robots.g1 import G1_ACTION_SCALE
from z_lab.assets.robots.g1_23 import G1_23DOF_ACTION_SCALE
from z_lab.tasks.dreamwaq import mdp


def _make_runner(steps=3, mini_batches=2):
    runner_cfg = load_cfg_from_registry("ZLab-DreamWaQ-Unitree-G1", "rsl_rl_cfg_entry_point")
    cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, check_rsl_rl_version()).to_dict()
    cfg.update(num_steps_per_env=steps)
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=mini_batches, desired_kl=1e-9)
    obs = TensorDict(
        {"policy": torch.randn(4, 5, 96), "decoder_velocity": torch.randn(4, 3), "critic": torch.randn(4, 276)}, [4]
    )
    env = SimpleNamespace(num_envs=4, num_actions=29, cfg={}, get_observations=lambda: obs)
    return OnPolicyRunner(env, cfg, device="cpu"), obs


def test_dreamwaq_update_and_blind_export(tmp_path):
    runner, obs = _make_runner()
    alg = runner.alg
    initial = [next(module.parameters()).detach().clone() for module in (alg.actor, alg.critic, alg.encoder)]
    rates = []
    alg.optimizer.register_step_pre_hook(lambda opt, *args: rates.append(tuple(g["lr"] for g in opt.param_groups)))
    with torch.inference_mode():
        for step in range(3):
            alg.act(obs)
            done = torch.full((4,), step == 2)
            obs = obs.clone()
            obs["policy"].normal_()
            alg.process_env_step(obs, torch.tensor([1.0, 1.0, 3.0, 3.0]), done, {})
        alg.compute_returns(obs)
        rollout = alg.storage.observations.flatten(0, 1)
        torch.testing.assert_close(rollout["policy"], rollout["encoder"][:, -1])
        sampled = alg.encoder(rollout["encoder"], stochastic_output=True, noise=rollout["noise"])
        torch.testing.assert_close(rollout["context"], sampled)
        alg.actor(rollout.copy().set("context", sampled), stochastic_output=True)
        log_prob = alg.actor.get_output_log_prob(alg.storage.actions.flatten(0, 1))
        torch.testing.assert_close(log_prob.flatten(), alg.storage.actions_log_prob.flatten())
    losses = alg.update()
    assert len(rates) == 2 and all(actor == encoder for actor, encoder in rates)
    assert rates[0] != rates[1]
    assert alg.encoder.obs_normalizer.count.item() == 12
    assert set(losses) == {
        "surrogate",
        "entropy",
        "value",
        "velocity",
        "reconstruction",
        "context_kl",
        "autoencoder",
    }
    assert losses["autoencoder"] == pytest.approx(sum(losses[k] for k in ("velocity", "reconstruction", "context_kl")))
    for module, before in zip((alg.actor, alg.critic, alg.encoder), initial, strict=True):
        assert not torch.equal(next(module.parameters()), before)

    checkpoint = str(tmp_path / "model.pt")
    runner.save(checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    assert "boot_probability" not in saved
    saved["boot_probability"] = torch.tensor(0.0)
    torch.save(saved, checkpoint)
    policy = runner.get_inference_policy()
    blind = obs.select("policy")
    expected = policy(blind)
    restored, _ = _make_runner()
    restored.load(checkpoint)
    torch.testing.assert_close(restored.get_inference_policy()(blind), expected)
    assert restored.alg.learning_rate == alg.learning_rate
    context = torch.jit.script(alg.encoder.as_jit())(blind["policy"])
    actor = torch.jit.script(policy.as_jit())
    torch.testing.assert_close(actor(torch.cat((blind["policy"][:, -1], context), dim=-1)), expected)


def test_encoder_samples_velocity_and_latent_and_replays_noise():
    encoder = DreamWaQVAE((5, 78), 16, [32])
    history = torch.randn(4, 5, 78)
    mean, logvar = encoder.encode(history)
    deterministic = encoder(history)
    torch.testing.assert_close(deterministic, mean)
    sampled = encoder(history, stochastic_output=True)
    assert not torch.equal(sampled[:, :3], mean[:, :3])
    assert not torch.equal(sampled[:, 3:], mean[:, 3:])
    noise = torch.randn_like(mean)
    replay = encoder(history, stochastic_output=True, noise=noise)
    torch.testing.assert_close(replay, mean + noise * (0.5 * logvar).exp())


def test_last_step_supervises_only_real_successors():
    runner, obs = _make_runner(steps=1, mini_batches=1)
    alg = runner.alg
    with torch.inference_mode():
        for parameter in alg.encoder.decoder.parameters():
            parameter.zero_()
        obs["decoder_velocity"].fill_(2.0)
        alg.act(obs)
        successor = obs.clone()
        successor["policy"].fill_(100.0)
        successor["policy"][:2, -1] = 3.0
        successor["decoder_velocity"].fill_(100.0)
        done = torch.tensor([False, False, True, True])
        alg.process_env_step(successor, torch.arange(4).float(), done, {"time_outs": torch.tensor([0, 0, 1, 0])})
        alg.compute_returns(successor)
        mean, logvar = alg.encoder.encode(obs["policy"][:2])
        expected = torch.nn.functional.gaussian_nll_loss(
            mean[:, :3], torch.full_like(mean[:, :3], 2), logvar[:, :3].exp()
        ).item()
        expected_reconstruction = alg.encoder.obs_normalizer(successor["policy"][:2, -1]).square().mean().item()
    losses = alg.update()
    assert losses["velocity"] == pytest.approx(expected)
    assert losses["reconstruction"] == pytest.approx(expected_reconstruction)


def test_actor_updates_encoder_even_when_all_transitions_are_terminal():
    runner, obs = _make_runner(steps=1, mini_batches=1)
    alg = runner.alg
    before = alg.encoder.latent_mean.weight.detach().clone()
    with torch.inference_mode():
        alg.act(obs)
        alg.process_env_step(obs, torch.arange(4).float(), torch.ones(4, dtype=torch.bool), {})
        alg.compute_returns(obs)
    losses = alg.update()
    assert losses["autoencoder"] == 0
    assert not torch.equal(before, alg.encoder.latent_mean.weight)
    assert all(p.grad is None for p in alg.encoder.decoder.parameters())


def test_action_smoothness_uses_three_actions_from_the_same_episode():
    actions = SimpleNamespace(action=torch.zeros(2, 1), prev_action=torch.zeros(2, 1))
    env = SimpleNamespace(action_manager=actions, num_envs=2, device="cpu")
    term = mdp.ActionSmoothnessL2(RewardTermCfg(func=mdp.ActionSmoothnessL2, weight=-0.01), env)

    def step(first, second):
        actions.prev_action.copy_(actions.action)
        actions.action[:, 0] = torch.tensor([first, second])
        return term(env)

    torch.testing.assert_close(step(1.0, 1.0), torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(step(2.0, 2.0), torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(step(3.0, 4.0), torch.tensor([0.0, 1.0]))

    term.reset(torch.tensor([0]))
    actions.action[0] = 0.0
    torch.testing.assert_close(step(-2.0, 8.0), torch.tensor([0.0, 4.0]))
    torch.testing.assert_close(step(0.0, 12.0), torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(step(4.0, 16.0), torch.tensor([4.0, 0.0]))


def test_local_ground_height_on_stairs():
    def scanner(*heights):
        hits = torch.zeros(1, len(heights), 3)
        hits[0, :, 2] = torch.tensor(heights)
        return SimpleNamespace(data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits)))

    scene = {
        "robot": SimpleNamespace(
            data=SimpleNamespace(
                root_link_pos_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, -0.3]])),
            )
        ),
        "height_scanner": scanner(-1.0, -1.0, -1.0),
        "left_foot_scanner": scanner(-0.8, -1.0, float("inf")),
        "right_foot_scanner": scanner(-1.2, -1.4, -1.3),
    }
    env = SimpleNamespace(scene=scene)
    sensor_names = ("left_foot_scanner", "right_foot_scanner")
    torch.testing.assert_close(
        mdp.terrain_scan(env, ("height_scanner", *sensor_names)),
        torch.tensor([[0.2, 0.2, 0.2, 0.0, 0.2, -1.0, 0.4, 0.6, 0.5]]),
    )
    assert not mdp.low_base(env, ("height_scanner",), 0.2).item()
    scene["height_scanner"].data.ray_hits_w.torch[0, 1, 2] = -0.4
    assert mdp.low_base(env, ("height_scanner",), 0.2).item()


@pytest.mark.parametrize("robot", ["Unitree-G1", "Unitree-G1-23DOF", "DR02"])
def test_terrain_curriculum_matches_training_and_play(robot):
    cfg = load_cfg_from_registry(f"ZLab-DreamWaQ-{robot}", "env_cfg_entry_point")
    assert cfg.curriculum.terrain_levels is not None
    assert cfg.scene.terrain.terrain_generator.curriculum is True

    cfg.play_mode()
    assert cfg.curriculum.terrain_levels is None
    assert cfg.scene.terrain.terrain_generator.curriculum is False


@pytest.mark.parametrize("normalize", [True, False])
def test_encoder_losses(normalize):
    encoder = DreamWaQVAE((2, 2), 2, [4], obs_normalization=normalize)
    history = torch.tensor([[[10.0, 20.0], [6.0, 12.0]], [[8.0, 14.0], [4.0, 10.0]]])
    encoder.update_normalization(history)
    target = torch.tensor([[9.0, 12.0], [7.0, 18.0]])
    velocity = torch.ones(2, 3)
    with torch.no_grad():
        for parameter in encoder.decoder.parameters():
            parameter.zero_()
    mean, logvar = encoder.encode(history)
    losses = encoder.compute_losses(mean, logvar, velocity, target)
    torch.testing.assert_close(losses["reconstruction"], encoder.obs_normalizer(target).square().mean())
    torch.testing.assert_close(
        losses["velocity"], torch.nn.functional.gaussian_nll_loss(mean[:, :3], velocity, logvar[:, :3].exp())
    )
    assert all(value.requires_grad for value in losses.values())
    if normalize:
        assert encoder.obs_normalizer.count.item() == 4


@pytest.mark.parametrize(
    ("robot", "action_scale"),
    [("Unitree-G1", G1_ACTION_SCALE), ("Unitree-G1-23DOF", G1_23DOF_ACTION_SCALE), ("DR02", DR02_ACTION_SCALE)],
)
def test_dreamwaq_training_defaults(robot, action_scale):
    task = f"ZLab-DreamWaQ-{robot}"
    env = load_cfg_from_registry(task, "env_cfg_entry_point")
    runner = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    assert env.observations.policy.history_length == 5
    assert not env.observations.policy.flatten_history_dim
    assert env.actions.joint_position.scale == action_scale
    assert set(env.actions.joint_position.joint_names) == action_scale.keys()
    assert env.rewards.action_smoothness_l2.weight == -0.01
    assert env.rewards.gait.weight == 0.5
    assert env.rewards.feet_orientation.weight == -1.0
    assert runner.actor.distribution_cfg.init_std == 0.5
    assert runner.encoder.beta == 0.01


def test_foot_orientation_on_slope_contact_and_steps():
    x, y = torch.meshgrid(torch.linspace(-0.075, 0.075, 6), torch.linspace(-0.045, 0.045, 4), indexing="ij")
    hits = torch.stack([x, y, 0.5 * x], dim=-1).reshape(1, 24, 3)
    angle = -torch.atan(torch.tensor(0.5)) / 2
    quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, angle.sin(), 0.0, angle.cos()]]])
    force = torch.zeros(1, 4, 2, 3)
    force[..., 2] = 100.0
    scene = {
        "robot": SimpleNamespace(data=SimpleNamespace(body_link_quat_w=SimpleNamespace(torch=quat))),
        "contact": SimpleNamespace(
            data=SimpleNamespace(
                net_forces_w_history=SimpleNamespace(torch=force),
                force_matrix_w_history=SimpleNamespace(torch=torch.zeros(1, 4, 2, 1, 3)),
            )
        ),
        "left": SimpleNamespace(data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits))),
        "right": SimpleNamespace(data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits.clone()))),
    }
    env = SimpleNamespace(scene=scene, cfg=SimpleNamespace(decimation=4))
    args = (env, SceneEntityCfg("robot"), SceneEntityCfg("contact"), ("left", "right"), 40.0, 0.015, 0.0)
    assert mdp.feet_orientation(*args).item() == pytest.approx(1 - 1 / 1.25**0.5, abs=1e-6)
    force[:, 0, 0, 2] = 0
    assert mdp.feet_orientation(*args).item() < 1e-6
    force[:, 0, 0, 2] = 100
    hits[:, :12, 2] += 0.2
    assert mdp.feet_orientation(*args).item() < 1e-6
    hits[:, 0, 2] = torch.inf
    assert mdp.feet_orientation(*args).item() < 1e-6
