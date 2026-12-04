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
from scribblez.draw_net.model import TILE_KINDS, DrawValueModel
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
    assert targets == [("wld", (3,)), ("bag", (TILE_KINDS,)), ("drew", (1,)), ("event", (2,))]
    drew = batch["drew"].numpy()[:, 0] > 0
    draw, bag = batch["input_draw"].numpy(), batch["bag"].numpy()
    assert drew.any()
    assert np.all(draw[drew] <= bag[drew])
    assert np.all((draw[drew].sum(axis=1) >= 1) & (draw[drew].sum(axis=1) <= 7))
    assert not draw[~drew].any() and not bag[~drew].any()


def _shape(trunk: str) -> ValueNetShape:
    return ValueNetShape(trunk=trunk, width=16, depth=1, num_heads=2)


@pytest.mark.parametrize("trunk", TRUNKS)
def test_rating_many_draws_at_once_matches_rating_each(batch, trunk):
    torch.manual_seed(0)
    model = DrawValueModel(_shape(trunk)).eval()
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
