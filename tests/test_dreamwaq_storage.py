"""Verify alignment and padding of DreamWaQ rollout samples."""

import pytest
import torch
from rsl_rl.storage import DreamWaQStorage
from tensordict import TensorDict


def observations(step: int) -> TensorDict:
    policy = torch.tensor([[step], [100 + step]], dtype=torch.float32)
    return TensorDict({"policy": policy, "decoder_velocity": policy * 10}, batch_size=[2])


@pytest.mark.parametrize(("frame", "strike"), [(5, 1), (3, 2)])
def test_sample_uses_real_successors_and_pads_only_history(frame, strike):
    storage = DreamWaQStorage(2, 7, observations(0), frame=frame, strike=strike)
    for step in range(7):
        storage.add_transition(observations(step), torch.tensor([step == 2, step == 4]))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        batch = storage.sample(256)

    history = batch.policy_history.squeeze(-1)
    current = history[:, 0]
    assert set(current.tolist()) == {0, 1, 3, 4, 5, 100, 101, 102, 103, 105}
    torch.testing.assert_close(batch.decoder_velocity[:, 0], current * 10)
    torch.testing.assert_close(batch.next_policy[:, 0], current + 1)
    for value in current.unique().tolist():
        start = max(first for first in (0, 3, 100, 105) if first <= value)
        expected = [max(start, value - i * strike) for i in range(frame)]
        assert history[current == value].unique(dim=0).tolist() == [expected]


def test_sample_requires_same_episode_pair_after_clear():
    storage = DreamWaQStorage(2, 3, observations(0))
    storage.add_transition(observations(0), torch.tensor([False, False]))
    storage.add_transition(observations(1), torch.tensor([False, False]))
    storage.clear()
    storage.add_transition(observations(2), torch.tensor([True, True]))
    with pytest.raises(ValueError, match="same-episode"):
        storage.sample(1)
    storage.add_transition(observations(3), torch.tensor([False, True]))
    with pytest.raises(ValueError, match="same-episode"):
        storage.sample(1)
    storage.add_transition(observations(4), torch.tensor([True, True]))
    batch = storage.sample(1)
    assert batch.policy_history.squeeze(-1).tolist() == [[3] * 5]
    assert batch.next_policy.item() == 4
