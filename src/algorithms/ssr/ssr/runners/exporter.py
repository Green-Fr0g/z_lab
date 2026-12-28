"""Write deterministic recurrent SSR policies for deployment."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

from ..models import SSRPolicy

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper


def _joint_parameter(value: float | torch.Tensor, num_actions: int) -> list[float]:
    """Expand action parameters to the deployed joint order."""
    parameter = torch.as_tensor(value)
    if parameter.ndim == 2:
        parameter = parameter[0]
    return parameter.expand(num_actions).cpu().tolist()


@torch.no_grad()
def export_policy(policy: SSRPolicy, env: RslRlVecEnvWrapper, path: str | Path) -> tuple[Path, Path]:
    """Export a TorchScript and ONNX policy with the task's deployment metadata."""
    import onnx

    task = env.unwrapped
    action = task.action_manager.get_term("joint_position")
    num_actions = action.action_dim
    gru = policy.encoder.temporal_encoder
    depth_params = task.cfg.observations.depth.depth_image.params
    metadata = {
        "joint_names": list(action._joint_names),
        "action_scale": _joint_parameter(action._scale, num_actions),
        "action_offset": _joint_parameter(action._offset, num_actions),
        "clip_actions": env.clip_actions,
        "control_dt": task.step_dt,
        "observation_names": list(task.observation_manager.active_terms["policy"]),
        "observation_term_widths": [shape[-1] for shape in task.observation_manager.group_obs_term_dim["policy"]],
        "history_frames": policy.encoder.frame,
        "history_layout": "frame-major, oldest to newest",
        "proprioception_dim": policy.encoder.proprioception_dim,
        "depth_shape": [1, 36, 36],
        "depth_unit": "metre",
        "depth_crop_tblr": list(depth_params["crop"]),
        "depth_range": list(depth_params["depth_range"]),
        "hidden_state_layout": [gru.num_layers, "batch", gru.hidden_size],
    }

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    model = policy.as_onnx().cpu().eval()
    batch = torch.export.Dim("batch")
    with TemporaryDirectory(dir=directory) as run_directory:
        staging = Path(run_directory)
        pt_path = staging / "policy.pt"
        onnx_path = staging / "policy.onnx"
        scripted = torch.jit.freeze(torch.jit.script(model))
        torch.jit.save(scripted, str(pt_path), _extra_files={"metadata.json": json.dumps(metadata)})
        torch.onnx.export(
            model,
            model.get_dummy_inputs(),
            onnx_path,
            input_names=model.input_names,
            output_names=model.output_names,
            dynamic_shapes=({0: batch}, {0: batch}, {1: batch}),
            opset_version=18,
            dynamo=True,
            external_data=False,
        )
        graph = onnx.load(onnx_path)
        onnx.helper.set_model_props(graph, {name: json.dumps(value) for name, value in metadata.items()})
        onnx.checker.check_model(graph)
        onnx.save(graph, onnx_path)
        return pt_path.replace(directory / pt_path.name), onnx_path.replace(directory / onnx_path.name)
