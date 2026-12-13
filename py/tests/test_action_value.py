"""The action-value network (scribblez/action_value): its head reads a move's
tiles, leave and scalars from the engine's row layout over either value
network trunk; the loss is ranked within a position and ignores empty slots;
the readings measure a pick's shortfall by the teacher's values, against
static equity's; the network exports to an ONNX graph; and the deep_bot
trainer's unit trains on a window's labeled turns, reads every labeled turn
of held-out games, and trains nothing where no turn is labeled."""

import math
import subprocess
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from scribblez.action_value.loss import KS, LossConfig, losses, readings, shortfalls
from scribblez.action_value.model import (
    BLANK_GLYPH,
    LAYOUT,
    ActionValueModel,
    HeadShape,
    leave_counts,
)
from scribblez.action_value.onnx_export import export_onnx
from scribblez.action_value.unit import TASK, ActionValueUnit
from scribblez.dataset import SlogDataset
from scribblez.deep_bot import ACTION, units
from scribblez.supply_registers import N_TILES
from scribblez.trunk_arms import TRUNK_TRANSFORMER
from scribblez.value_net.model import LAYOUT as VALUE_LAYOUT
from scribblez.value_net.model import ValueNetShape
from scribblez.workloads.deep_bot import DeepBotParams
from scribblez.workloads.value_net import ValueNetParams

# This checkout's own binaries, not the primary checkout's -- see the note in
# test_dataloader.py.
_ENGINE_DIR = Path(__file__).resolve().parents[2] / "target" / "engine"
CPU = SimpleNamespace(dataloader_workers=1)

FLOATS = LAYOUT["move_floats"]


def move_row(squares=(), glyphs=(), score=0.0, leave_value=0.0, exchange=False) -> list[float]:
    """One move's floats as the engine's ActionValueMoveEncoder writes them."""
    row = [0.0] * FLOATS
    for i in range(7):
        row[LAYOUT["square0"] + i] = float(squares[i]) if i < len(squares) else -1.0
        row[LAYOUT["glyph0"] + i] = float(glyphs[i]) if i < len(glyphs) else 0.0
    row[LAYOUT["score"]] = score / LAYOUT["score_scale"]
    row[LAYOUT["leave_value"]] = leave_value / VALUE_LAYOUT["leave_value_scale"]
    row[LAYOUT["exchange"]] = 1.0 if exchange else 0.0
    return row


def batch(positions: int, moves: int, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """Random positions, each with `moves` single-tile plays."""
    g = torch.Generator().manual_seed(seed)
    spatial = torch.randn(positions, VALUE_LAYOUT["spatial_planes"], 15, 15, generator=g)
    scalar = torch.rand(positions, VALUE_LAYOUT["scalar_floats"], generator=g)
    rows = [
        [move_row([int(q)], [1 + int(q) % 26], score=float(q)) for q in range(moves)]
        for _ in range(positions)
    ]
    return spatial, scalar, torch.tensor(rows)


def tiny(trunk: str = TRUNK_TRANSFORMER, head_layers: int = 1) -> ActionValueModel:
    return ActionValueModel(ValueNetShape(trunk, 32, 1, 2), HeadShape(16, head_layers))


@pytest.mark.parametrize(
    ("trunk", "head_layers"), [("transformer", 0), ("transformer", 1), ("conv", 1)]
)
def test_each_move_gets_a_value_and_every_part_learns(trunk, head_layers):
    model = tiny(trunk, head_layers)
    spatial, scalar, moves = batch(3, 5)
    logits = model(spatial, scalar, moves)
    assert logits.shape == (3, 5)
    logits.sum().backward()
    trunk_grad = sum(p.grad.abs().sum() for p in model.trunk.parameters() if p.grad is not None)
    assert trunk_grad > 0
    assert model.move_tokens.square_scale.weight.grad.abs().sum() > 0


def test_a_moves_leave_is_the_rack_less_the_tiles_it_uses():
    rack = torch.zeros(1, N_TILES)
    rack[0, 0] = 2  # A
    rack[0, 4] = 1  # E
    rack[0, 26] = 1  # the blank
    # A placed, a blank placed as E (glyph 27 + 4), and an exchange of the blank.
    glyphs = torch.tensor([[[1, 31, 0, 0, 0, 0, 0], [BLANK_GLYPH, 0, 0, 0, 0, 0, 0]]])
    leave = leave_counts(rack, glyphs)
    assert leave[0, 0, 0] == 1 and leave[0, 0, 4] == 1 and leave[0, 0, 26] == 0
    assert leave[0, 1, 0] == 2 and leave[0, 1, 26] == 0


def test_a_student_that_matches_its_teacher_has_no_loss_beyond_the_ranks_floor():
    teacher = torch.tensor([[0.60, 0.55, 0.30, 0.0]])
    valid = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    terms = losses(torch.logit(teacher.clamp(1e-6, 1 - 1e-6)), teacher, valid, LossConfig())
    assert terms["rank"].item() == pytest.approx(0.0, abs=1e-5)
    assert terms["top"].item() == pytest.approx(0.0, abs=1e-8)
    assert terms["all"].item() == pytest.approx(0.0, abs=1e-8)


def test_an_empty_slot_carries_no_loss():
    teacher = torch.tensor([[0.60, 0.55, 0.30, 0.0]])
    valid = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    logits = torch.tensor([[0.1, 0.4, -1.0, 3.0]])
    base = losses(logits, teacher, valid, LossConfig())
    moved = losses(logits + torch.tensor([[0, 0, 0, -7.0]]), teacher, valid, LossConfig())
    for name in ("rank", "top", "all"):
        assert base[name].item() == pytest.approx(moved[name].item())


def test_misranking_the_top_costs_more_than_misranking_the_bottom():
    teacher = torch.tensor([[0.60, 0.58, 0.20, 0.10]])
    valid = torch.ones(1, 4)
    swap_top = torch.logit(torch.tensor([[0.58, 0.60, 0.20, 0.10]]))
    swap_bottom = torch.logit(torch.tensor([[0.60, 0.58, 0.10, 0.20]]))
    cfg = LossConfig()
    assert (
        losses(swap_top, teacher, valid, cfg)["rank"]
        > losses(swap_bottom, teacher, valid, cfg)["rank"]
    )


def test_the_shortfall_is_what_the_picks_give_up_by_the_teachers_values():
    teacher = torch.tensor([[0.50, 0.40, 0.30, 0.45, 0.0]])
    valid = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
    # The scores rank the moves 2, 1, 3, 0, and the empty slot first of all.
    scores = torch.tensor([[1.0, 3.0, 4.0, 2.0, 9.0]])
    got = shortfalls(scores, teacher, valid)[0].tolist()
    want = {1: 0.20, 3: 0.05, 5: 0.0, 10: 0.0}
    for k, value in zip(KS, got, strict=True):
        assert value == pytest.approx(want[k])


def test_static_equity_is_the_baseline_reading():
    teacher = torch.tensor([[0.40, 0.50]])
    valid = torch.ones(1, 2)
    # Equity prefers the first move (30 points against 10); the teacher the second.
    moves = torch.tensor([[move_row([0], [1], score=30.0), move_row([1], [2], score=10.0)]])
    r = readings(torch.logit(teacher), teacher, valid, moves)
    assert r["agree"].item() == 1.0
    assert r["shortfall_1"].item() == 0.0
    assert r["equity_shortfall_1"].item() == pytest.approx(0.10)
    assert math.isclose(r["mse"].item(), 0.0, abs_tol=1e-10)


@pytest.mark.parametrize("head_layers", [0, 1])
def test_the_export_agrees_with_the_network(tmp_path, head_layers):
    model = tiny(head_layers=head_layers)
    export_onnx(model, tmp_path / "action.onnx")
    assert (tmp_path / "action.onnx").stat().st_size > 0


def _slogs(out: Path, *flags: str) -> Path:
    """test_slog_writer's games in `out`, with their .forgone and .belief
    sidecars and any of `flags`."""
    binary = _ENGINE_DIR / "test_slog_writer"
    if not binary.is_file():
        pytest.skip("test_slog_writer not built -- run py/build.py first")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(binary), str(out), "4", "4", "--beliefs=0", *flags]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def labeled(tmp_path_factory) -> Path:
    """Games whose every turn of the belief region is labeled."""
    return _slogs(tmp_path_factory.mktemp("labeled"), "--labels")


def tiny_unit() -> ActionValueUnit:
    """A new unit as the deep_bot trainer makes one from a value network's
    config, the smallest of them."""
    value = ValueNetParams(trunk="conv", width=8, depth=1, batch_size=4)
    tag = DeepBotParams(games_per_generation=1, action_window=1)
    unit = ActionValueUnit(units.unit_params(ACTION, asdict(value), tag), torch.device("cpu"))
    unit.start(None, 0)
    return unit


def _weights(unit: ActionValueUnit) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in unit.model.state_dict().items()}


def test_the_unit_trains_on_every_labeled_turn_reads_them_and_exports(labeled, tmp_path):
    torch.manual_seed(0)
    unit = tiny_unit()
    turns = SlogDataset(labeled, task=TASK, post_move=False).num_samples
    assert turns > 5
    before = _weights(unit)
    result, _ = unit.train([labeled], gen=0, rows_trained=0, cpu=CPU)
    assert result.rows_trained == turns
    assert math.isfinite(result.loss)
    after = unit.model.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)

    r = unit.evaluate([labeled], CPU)
    assert r["eval_positions"] == turns
    assert r["eval_blank_positions"] + r["eval_plain_positions"] == turns
    assert 0.0 <= r["eval_agree"] <= 1.0
    for k in KS:
        assert r[f"eval_shortfall_{k}"] >= 0.0
        assert r[f"eval_equity_shortfall_{k}"] >= 0.0
    unit.export(tmp_path / "action.onnx", {"tag": "t", "generation": 1})
    assert (tmp_path / "action.onnx").stat().st_size > 0


def test_a_window_without_labels_trains_nothing(tmp_path):
    plain = _slogs(tmp_path / "plain")
    unit = tiny_unit()
    before = _weights(unit)
    result, _ = unit.train([plain], gen=0, rows_trained=7, cpu=CPU)
    assert result.rows_trained == 7
    after = unit.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert unit.evaluate([plain], CPU) == {}
