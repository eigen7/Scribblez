"""Export an ActionValueModel to ONNX: each deep_bot release's action.onnx,
and the graphs phase 1's TensorRT timing builds
(docs/plans/deep_bot_action_values.md). The engine does not serve it yet.

The graph takes an action-value row's inputs, `input_spatial` (positions, 83,
15, 15), `input_scalar` (positions, 126) and `input_moves` (positions, moves,
move floats), and emits `move_value` logits (positions, moves). Both the
positions and the moves are dynamic axes. The metadata carries the row's
format version, the leave values its scalars and moves were priced with, the
trunk and head, and the provenance.
"""

from pathlib import Path

import torch

from scribblez.action_value.model import LAYOUT, RACK_SIZE, ActionValueModel
from scribblez.ffi import DEFAULT_LEXICON
from scribblez.onnx_export_util import export_graph
from scribblez.value_net.model import LAYOUT as VALUE_LAYOUT

GRAPH = "action_value"
INPUTS = ("input_spatial", "input_scalar", "input_moves")
OUTPUT = "move_value"
FORMAT_KEY = "value_net_format_version"
TABLE_KEY = "leave_values"


def export_onnx(
    model: ActionValueModel,
    path: str | Path,
    *,
    leave_values: str = "",
    provenance: dict[str, object] | None = None,
    opset: int = 17,
):
    """Export `model` in eval mode to `path`, atomically. `leave_values` is
    the content hash of the leave values its rows were priced with;
    `provenance` is recorded verbatim."""
    model.eval()
    device = next(model.parameters()).device
    spatial = torch.zeros(1, VALUE_LAYOUT["spatial_planes"], 15, 15, device=device)
    scalar = torch.zeros(1, VALUE_LAYOUT["scalar_floats"], device=device)
    moves = torch.zeros(1, 4, LAYOUT["move_floats"], device=device)
    moves[..., LAYOUT["square0"] : LAYOUT["square0"] + RACK_SIZE] = -1
    axes = {"input_spatial": {0: "batch"}, "input_scalar": {0: "batch"}}
    axes |= {"input_moves": {0: "batch", 1: "moves"}, OUTPUT: {0: "batch", 1: "moves"}}
    export_graph(
        model,
        (spatial, scalar, moves),
        path,
        input_names=INPUTS,
        output_names=(OUTPUT,),
        dynamic_axes=axes,
        metadata={
            "graph": GRAPH,
            FORMAT_KEY: str(VALUE_LAYOUT["format_version"]),
            TABLE_KEY: leave_values,
            "lexicon": DEFAULT_LEXICON,
            "trunk": model.shape.trunk,
            "head_layers": str(model.head_shape.layers),
            **{k: str(v) for k, v in (provenance or {}).items()},
        },
        opset=opset,
    )
