"""Export a DrawValueModel to ONNX for the engine's TensorRT loader
(engine/include/nn/model_specs.h, DrawValueSpec).

The graph takes a refill's context (`input_spatial`, (batch, 83, 15, 15),
and `input_scalar`, (batch, 126): a value network row) and its RATINGS draws
(`input_draws`, (batch, RATINGS, 27) tile counts, the actual draw first) with
each draw's baseline logit (`input_base`, (batch, RATINGS)), which a residual
model adds to its correction and any other ignores; and it emits each draw's
logit of the drawer's expected result (`draw_logits`, (batch, RATINGS)).
The metadata carries the context row's format version, the leave values its
scalars were priced with (which the engine checks before loading), whether the
model is residual, and the provenance."""

from pathlib import Path

import torch
from torch import nn

from scribblez.draw_net.model import TILE_KINDS, DrawValueModel
from scribblez.ffi import DEFAULT_LEXICON, format_layout
from scribblez.onnx_export_util import export_graph
from scribblez.value_net.model import LAYOUT

# Must match the engine's nn::kGraphDrawValue and DrawValueSpec.
GRAPH = "draw_value"
RATINGS = format_layout()["constants"]["draw_value"]["ratings"]
INPUTS = ("input_spatial", "input_scalar", "input_draws", "input_base")
OUTPUTS = ("draw_logits",)
FORMAT_KEY = "value_net_format_version"
TABLE_KEY = "leave_values"


class _ExportGraph(nn.Module):
    def __init__(self, model: DrawValueModel):
        super().__init__()
        self.model = model

    def forward(self, input_spatial, input_scalar, input_draws, input_base):
        context = self.model.context_features(input_spatial, input_scalar)
        base = input_base if self.model.residual else None
        return (self.model.rate(context, input_draws, base),)


def export_onnx(
    model: DrawValueModel,
    path: str | Path,
    *,
    leave_values: str,
    provenance: dict[str, object],
    board_size: int = 15,
    opset: int = 17,
):
    """Export `model` in eval mode to `path`, atomically. `leave_values` is
    the content hash of the leave values its context rows were priced with;
    `provenance` is recorded verbatim."""
    model.eval()
    device = next(model.parameters()).device
    dummies = (
        torch.zeros(1, LAYOUT["spatial_planes"], board_size, board_size, device=device),
        torch.zeros(1, LAYOUT["scalar_floats"], device=device),
        torch.zeros(1, RATINGS, TILE_KINDS, device=device),
        torch.zeros(1, RATINGS, device=device),
    )
    export_graph(
        _ExportGraph(model),
        dummies,
        path,
        input_names=INPUTS,
        output_names=OUTPUTS,
        dynamic_axes={name: {0: "batch"} for name in (*INPUTS, *OUTPUTS)},
        metadata={
            "graph": GRAPH,
            FORMAT_KEY: str(LAYOUT["format_version"]),
            TABLE_KEY: leave_values,
            "lexicon": DEFAULT_LEXICON,
            "trunk": model.shape.trunk,
            "residual": str(int(model.residual)),
            **{k: str(v) for k, v in provenance.items()},
        },
        opset=opset,
    )
