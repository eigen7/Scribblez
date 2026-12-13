"""Export an ActionValueModel to ONNX, for timing under TensorRT (phase 1 of
docs/plans/deep_bot_action_values.md); the engine does not serve it yet.

The graph takes an action-value row's inputs, `input_spatial` (positions, 83,
15, 15), `input_scalar` (positions, 126) and `input_moves` (positions, moves,
move floats), and emits `move_value` logits (positions, moves). Both the
positions and the moves are dynamic axes.
"""

from pathlib import Path

import torch

from scribblez.action_value.model import LAYOUT, ActionValueModel
from scribblez.onnx_export_util import export_graph
from scribblez.value_net.model import LAYOUT as VALUE_LAYOUT

GRAPH = "action_value"
INPUTS = ("input_spatial", "input_scalar", "input_moves")
OUTPUT = "move_value"


def export_onnx(model: ActionValueModel, path: str | Path, opset: int = 17):
    """Export `model` in eval mode to `path`, atomically."""
    device = next(model.parameters()).device
    spatial = torch.zeros(1, VALUE_LAYOUT["spatial_planes"], 15, 15, device=device)
    scalar = torch.zeros(1, VALUE_LAYOUT["scalar_floats"], device=device)
    moves = torch.zeros(1, 4, LAYOUT["move_floats"], device=device)
    moves[..., LAYOUT["square0"] : LAYOUT["square0"] + 7] = -1
    axes = {"input_spatial": {0: "batch"}, "input_scalar": {0: "batch"}}
    axes |= {"input_moves": {0: "batch", 1: "moves"}, OUTPUT: {0: "batch", 1: "moves"}}
    export_graph(
        model,
        (spatial, scalar, moves),
        path,
        input_names=INPUTS,
        output_names=(OUTPUT,),
        dynamic_axes=axes,
        metadata={"graph": GRAPH, "head_layers": str(model.shape.head_layers)},
        opset=opset,
    )
