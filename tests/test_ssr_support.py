"""Current sole support for the SSR foothold reward."""

from types import SimpleNamespace

import torch

from z_lab.tasks.ssr.ssr_env_cfg import ObservationsCfg


def test_support_deficiency_uses_valid_ground_and_strict_height_threshold():
    def query(xy):
        assert xy.shape == (2, 2, 50, 2)
        height = torch.zeros_like(xy[..., 0])
        valid = torch.ones_like(height, dtype=torch.bool)
        gap = torch.zeros_like(valid)
        # Right foot loses 20 distinct samples. Overlapping masks must not double count.
        valid[1, 0, :10] = False
        gap[1, 0, 5:15] = True
        height[1, 0, 15:20] = -0.025
        height[1, 0, 20:] = -0.024
        gap[1, 1] = True
        return height, valid, gap

    class Scene(dict):
        terrain = SimpleNamespace(height_map=SimpleNamespace(query=query))

    positions = torch.zeros(2, 2, 3)
    positions[0, 0, 2] = 0.1
    data = SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=positions),
        body_link_quat_w=SimpleNamespace(torch=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 2, 4)),
    )
    env = SimpleNamespace(device="cpu", common_step_counter=0, scene=Scene(robot=SimpleNamespace(data=data)))
    term = ObservationsCfg().feet_support_deficiency.feet_support_deficiency
    term.params["asset_cfg"].body_names = ["right", "left"]
    term.params["asset_cfg"].body_ids = [1, 0]
    term.params["offset"] = (0.0, 0.0, 0.0)
    result = term.func(term, env)(env, **term.params)
    torch.testing.assert_close(result, torch.tensor([[0.0, 1.0], [0.4, 1.0]]))
