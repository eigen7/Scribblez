"""The draw network (scribblez/draw_net): its rows, one per refill after a turn
(engine training/draw_value_task.h; the engine's tests check them against
the games' own refills), reach Python with their draws inside their bags;
and its model rates many draws of one context in one pass, the same as one
at a time, starting from a value network's trunk."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from scribblez import ffi
from scribblez.dataset import SlogDataset
from scribblez.draw_net.baseline import Baseline
from scribblez.draw_net.model import TILE_KINDS, DrawValueModel
from scribblez.draw_net.onnx_export import RATINGS, export_onnx
from scribblez.trunk_arms import TRUNKS
from scribblez.value_net.model import ValueNetModel, ValueNetShape

# This checkout's own binaries, not the primary checkout's -- see the note in
# test_dataloader.py.
_ENGINE_DIR = Path(__file__).resolve().parents[2] / "target" / "engine"
_TASK = "draw_value"


@pytest.fixture(scope="module")
def batch(tmp_path_factory) -> dict:
    binary = _ENGINE_DIR / "test_slog_writer"
    if not binary.is_file():
        pytest.skip("test_slog_writer not built -- run py/build.py first")
    out = tmp_path_factory.mktemp("draw_slogs")
    subprocess.run([str(binary), str(out), "8", "4"], check=True, capture_output=True)
    ds = SlogDataset(out, task=_TASK, apply_symmetry=False)
    return next(ds.iter_batches(batch_size=512, seed=0))


def test_the_rows_carry_the_context_the_draw_and_its_bag(batch):
    inputs = [(s.name, s.dims) for s in ffi.task_input_shapes(_TASK)]
    assert [name for name, _ in inputs] == ["input_spatial", "input_scalar", "input_draw"]
    assert inputs[:2] == [(s.name, s.dims) for s in ffi.task_input_shapes("value_net")]
    targets = [(s.name, s.dims) for s in ffi.task_target_shapes(_TASK)]
    assert targets == [
        ("wld", (3,)),
        ("bag", (TILE_KINDS,)),
        ("drew", (1,)),
        ("spread", (1,)),
        ("event", (2,)),
    ]
    drew = batch["drew"].numpy()[:, 0] > 0
    draw, bag = batch["input_draw"].numpy(), batch["bag"].numpy()
    assert drew.any()
    assert np.all(draw[drew] <= bag[drew])
    assert np.all((draw[drew].sum(axis=1) >= 1) & (draw[drew].sum(axis=1) <= 7))
    assert not draw[~drew].any() and not bag[~drew].any()


def _shape(trunk: str) -> ValueNetShape:
    return ValueNetShape(trunk=trunk, width=16, depth=1, num_heads=2)


@pytest.mark.parametrize("trunk", TRUNKS)
@pytest.mark.parametrize("tile_tokens", [False, True])
def test_rating_many_draws_at_once_matches_rating_each(batch, trunk, tile_tokens):
    torch.manual_seed(0)
    model = DrawValueModel(_shape(trunk), tile_tokens=tile_tokens).eval()
    spatial, scalar = batch["input_spatial"][:8], batch["input_scalar"][:8]
    draws = torch.stack([batch["input_draw"][:8], batch["bag"][:8].clamp(max=1)], dim=1)
    with torch.no_grad():
        together = model.rate(model.context_features(spatial, scalar), draws)
        each = [model(spatial, scalar, draws[:, m]) for m in range(2)]
    torch.testing.assert_close(together, torch.stack(each, dim=1))


def test_a_new_draw_network_starts_from_a_value_networks_trunk():
    torch.manual_seed(1)
    value = ValueNetModel(_shape("conv"))
    model = DrawValueModel.from_value_net(value)
    for (name, a), b in zip(
        value.trunk.state_dict().items(), model.trunk.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b), name


def test_a_new_residual_model_rates_as_the_baseline(batch):
    """Its correction starts at zero, so its logits are the baseline's."""
    torch.manual_seed(2)
    model = DrawValueModel(_shape("transformer"), residual=True, tile_tokens=True).eval()
    base = torch.linspace(-2.0, 2.0, 8)
    with torch.no_grad():
        logits = model(
            batch["input_spatial"][:8], batch["input_scalar"][:8], batch["input_draw"][:8], base
        )
    torch.testing.assert_close(logits, base)


def _counts(letters: str) -> np.ndarray:
    c = np.zeros(TILE_KINDS, dtype=np.int64)
    for ch in letters:
        c[TILE_KINDS - 1 if ch == "?" else ord(ch) - ord("A")] += 1
    return c


def test_a_seven_tile_rack_is_worth_its_sub_leaves_mean():
    """And a lone blank is worth something, an empty rack nothing."""
    baseline = Baseline()
    seven = baseline.rack_value(_counts("AEINRST")[None])[0]
    subs = baseline.rack_value(np.stack([_counts("AEINRST".replace(t, "", 1)) for t in "AEINRST"]))
    assert seven == pytest.approx(subs.mean())
    assert baseline.rack_value(np.stack([_counts("?"), _counts("")])).tolist()[1] == 0
    assert baseline.rack_value(_counts("?")[None])[0] > 0


def test_the_export_names_its_tensors_and_says_it_is_residual(tmp_path):
    """The engine's DrawValueSpec binds these names and widths; the parity
    test (gpu_parity.py) checks the values."""
    onnx = pytest.importorskip("onnx")
    model = DrawValueModel(_shape("conv"), residual=True)
    export_onnx(model, tmp_path / "draw.onnx", leave_values="lv", provenance={"tag": "t"})
    graph = onnx.load(tmp_path / "draw.onnx")
    dims = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim][1:]
        for v in [*graph.graph.input, *graph.graph.output]
    }
    assert dims["input_draws"] == [RATINGS, TILE_KINDS]
    assert dims["input_base"] == [RATINGS] and dims["draw_logits"] == [RATINGS]
    meta = {p.key: p.value for p in graph.metadata_props}
    assert (meta["graph"], meta["residual"], meta["leave_values"]) == ("draw_value", "1", "lv")
