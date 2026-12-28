"""RSL-RL on-policy loop with SSR checkpoint continuation."""

import torch
from rsl_rl.runners import OnPolicyRunner


class SSROnPolicyRunner(OnPolicyRunner):
    """Resume from the iteration after the last completed PPO update."""

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict | None:
        """Restore all selected SSR state while retaining RSL-RL's checkpoint format."""
        loaded_dict = torch.load(path, map_location=map_location or self.device, weights_only=True)
        if self.alg.load(loaded_dict, load_cfg, strict):
            self.current_learning_iteration = loaded_dict["iter"] + 1
        return loaded_dict.get("infos")
