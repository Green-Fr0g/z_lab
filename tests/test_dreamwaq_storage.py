"""Verify DreamWaQ replay windows across rollout, episode and ring boundaries."""

import pytest
import torch
from rsl_rl.storage import DreamWaQStorage
from tensordict import TensorDict


def rollout(first: int, length: int, resets: tuple[int, ...] = ()) -> tuple[TensorDict, torch.Tensor]:
    """One continuous environment and one with configurable terminal frames."""
    steps = torch.arange(first, first + length)
    policy = torch.stack((steps, steps + 100), dim=1).float().unsqueeze(-1)
    obs = TensorDict(
        {"policy": policy, "decoder_velocity": policy.expand(-1, -1, 3) * 10, "critic": policy},
        batch_size=[length, 2],
    )
    dones = torch.zeros(length, 2, 1, dtype=torch.bool)
    for reset in resets:
        dones[reset - first, 1] = True
    return obs, dones


def all_samples(storage, monkeypatch):
    """Choose each slot once to check the exact contents independently of random draws."""
    with monkeypatch.context() as patch:
        patch.setattr(torch, "randint", lambda high, size, device: torch.arange(high, device=device))
        batch = storage.sample(storage.num_samples)
    history = batch.policy_history.squeeze(-1)
    current = history[:, 0]
    torch.testing.assert_close(batch.decoder_velocity, current[:, None].expand(-1, 3) * 10)
    torch.testing.assert_close(batch.next_policy[:, 0], current + 1)
    return history[torch.argsort(current)]


@pytest.mark.parametrize(("frame", "strike", "length"), [(5, 1, 24), (3, 2, 2), (1, 1, 3), (5, 2, 1)])
def test_history_across_rollouts(frame, strike, length, monkeypatch):
    storage = DreamWaQStorage(2, 1, 256, frame=frame, strike=strike)
    resets = {length - 1, 2 * length - 2}
    for first in range(0, 4 * length, length):
        ends = tuple(t for t in resets if first <= t < first + length)
        obs, dones = rollout(first, length, ends)
        storage.insert(obs, dones)
        assert "done" not in obs
        obs["policy"].zero_()  # PPO reuses the same memory after each rollout.
        dones.fill_(True)

    expected = []
    for offset in (0, 100):
        start = 0
        for step in range(4 * length - 1):
            if offset and step in resets:
                start = step + 1
                continue
            expected.append([offset + max(start, step - i * strike) for i in range(frame)])
    assert storage.num_samples == len(expected)
    assert all_samples(storage, monkeypatch).tolist() == expected


@pytest.mark.parametrize(("frame", "strike"), [(5, 1), (3, 2), (1, 1)])
def test_ring_wrap_and_oversized_insert(frame, strike, monkeypatch):
    storage = DreamWaQStorage(2, 1, 7, frame=frame, strike=strike)
    assert storage.policy.shape == (7, 2, 1)
    assert storage.decoder_velocity.shape == (7, 2, 3)
    assert storage.dones.shape == (7, 2)
    resets = {1, 5, 9, 17, 21}
    end = 0
    for length in (1, 6, 2, 1, 7, 8, 2):
        ends = tuple(t for t in resets if end <= t < end + length)
        storage.insert(*rollout(end, length, ends))
        end += length
        oldest = max(0, end - storage.capacity)
        assert storage.size == end - oldest
        expected = []
        for offset in (0, 100):
            start = oldest
            for step in range(oldest, end - 1):
                if offset and step in resets:
                    start = step + 1
                    continue
                frames = [max(start, step - i * strike) for i in range(frame)]
                expected.append([offset + t for t in frames])
        assert storage.num_samples == len(expected)
        if expected:
            assert all_samples(storage, monkeypatch).tolist() == expected


def test_padding_after_overwrite_requires_a_real_successor(monkeypatch):
    storage = DreamWaQStorage(2, 1, 6)
    storage.insert(*rollout(0, 16, (11,)))
    history = all_samples(storage, monkeypatch)
    assert history[1].tolist() == [11, 10, 10, 10, 10]
    assert history[:, 0].tolist() == [10, 11, 12, 13, 14, 110, 112, 113, 114]
    assert history[6].tolist() == [112] * 5


def test_equal_observations_at_distinct_steps_are_valid():
    storage = DreamWaQStorage(2, 1, 6)
    storage.insert(*rollout(0, 1))
    assert storage.num_samples == 0
    storage.insert(*rollout(0, 1))
    assert storage.num_samples == 2
    batch = storage.sample(4)
    torch.testing.assert_close(batch.policy_history[:, 0], batch.next_policy)


def test_capacity_requires_history_and_real_successor():
    with pytest.raises(ValueError, match="Capacity"):
        DreamWaQStorage(2, 1, 9, frame=5, strike=2)


def test_empty_and_replacement_sampling():
    storage = DreamWaQStorage(2, 1, 8)
    obs, dones = rollout(0, 2)
    storage.insert(obs, torch.ones_like(dones))
    assert storage.num_samples == 0
    with pytest.raises(RuntimeError, match="empty"):
        storage.sample(1)
    storage.insert(*rollout(2, 2, (2,)))
    assert storage.num_samples == 1
    batches = list(storage.feed_forward_generator(3, 7))
    assert len(batches) == 3
    for batch in batches:
        assert batch.policy_history.shape == (7, 5, 1)
        assert (batch.policy_history == 2).all()
        assert (batch.next_policy == 3).all()
