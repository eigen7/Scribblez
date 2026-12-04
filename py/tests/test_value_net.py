"""The value_net workload: the model's arms, the per-square and
end-of-game heads' losses, the win table baseline's features against the
engine's own, the epoch and the held-out eval, the resume gate, and the
workload's registration."""

import dataclasses
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "target" / "engine"

if not (_ENGINE_DIR / "libscribblez_ffi.so").is_file():
    pytest.skip("libscribblez_ffi.so not built -- run py/build.py first", allow_module_level=True)

from scribblez import ffi, workloads  # noqa: E402
from scribblez.dataset import SlogDataset  # noqa: E402
from scribblez.generational.optim import recalibrate_batchnorm  # noqa: E402
from scribblez.params import ParamsError  # noqa: E402
from scribblez.paths import TagPaths  # noqa: E402
from scribblez.position_eval.train_loop import run_epoch  # noqa: E402
from scribblez.rack_inference import win_table  # noqa: E402
from scribblez.trunk_arms import TRUNKS  # noqa: E402
from scribblez.value_net import (  # noqa: E402
    belief_read,
    beliefs,
    evaluation,
    trainer,
    unit,
)
from scribblez.value_net.model import (  # noqa: E402
    FILLED,
    GLOBAL_SCALARS,
    LAYOUT,
    NORM_INPUT,
    POINTS_SCALE,
    SCALAR_FEATURES,
    UNLABELLED,
    EndPointsHead,
    GoingOutHead,
    OwnershipHead,
    SquarePointsHead,
    ValueNetModel,
    ValueNetShape,
)
from scribblez.value_net.wld_loss import EXPECTED_SCORE_MSE  # noqa: E402
from scribblez.workloads import value_net  # noqa: E402
from scribblez.workloads.base import TRT_WORKSPACE_GB  # noqa: E402

TASK = unit.TASK


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    binary = _ENGINE_DIR / "test_slog_writer"
    if not binary.is_file():
        pytest.skip("test_slog_writer not built")
    root = tmp_path_factory.mktemp("corpus")
    subprocess.run([str(binary), str(root), "8", "2"], check=True, capture_output=True)
    return root


@pytest.fixture(scope="module")
def belief_corpus(tmp_path_factory) -> Path:
    """Games with .belief sidecars holding the held-out set's draws, under
    test_slog_writer's stub rack model."""
    binary = _ENGINE_DIR / "test_slog_writer"
    if not binary.is_file():
        pytest.skip("test_slog_writer not built")
    root = tmp_path_factory.mktemp("belief_corpus")
    flags = [f"--beliefs={beliefs.HOLDOUT_DRAWS}"]
    subprocess.run([str(binary), str(root), "4", "2", *flags], check=True, capture_output=True)
    return root


@pytest.fixture(scope="module")
def batches(corpus) -> list[dict]:
    ds = SlogDataset(corpus, task=TASK, apply_symmetry=False, num_workers=1)
    return list(ds.iter_batches(64, seed=0))


def _shape(trunk: str) -> ValueNetShape:
    return ValueNetShape(trunk=trunk, width=16, depth=1, num_heads=2)


@pytest.mark.parametrize("trunk", TRUNKS)
@pytest.mark.parametrize("block", ["my_leave0", "opp_leave0", "unseen0", "opp_tilt0"])
def test_the_model_reads_every_per_tile_block(batches, trunk, block):
    """Belief mode's tilt included, though known-mode rows leave it 0."""
    torch.manual_seed(0)
    model = ValueNetModel(_shape(trunk)).eval()
    spatial, scalar = batches[0]["input_spatial"], batches[0]["input_scalar"]
    moved = scalar.clone()
    moved[:, LAYOUT[block] : LAYOUT[block] + 27] += 1.0
    with torch.no_grad():
        assert not torch.allclose(model(spatial, scalar)["wld"], model(spatial, moved)["wld"])


def test_scalar_features_normalize_counts_and_flag_zeros(batches):
    from scribblez.supply_registers import TILE_COUNTS
    from scribblez.value_net.model import scalar_features

    scalar = batches[0]["input_scalar"]
    features = scalar_features(scalar, torch.tensor(TILE_COUNTS, dtype=torch.float32))
    assert features.shape == (len(scalar), SCALAR_FEATURES)
    unseen = scalar[:, LAYOUT["unseen0"] : LAYOUT["unseen0"] + 27]
    normalized_unseen = features[:, 2 * 27 : 3 * 27]
    torch.testing.assert_close(normalized_unseen * torch.tensor(TILE_COUNTS).float(), unseen)
    zero_unseen = features[:, 5 * 27 : 6 * 27]
    torch.testing.assert_close(zero_unseen, (unseen == 0).float())
    tilt = scalar[:, LAYOUT["opp_tilt0"] : LAYOUT["opp_tilt0"] + 27]
    torch.testing.assert_close(features[:, 6 * 27 : 7 * 27], tilt)
    torch.testing.assert_close(features[:, -GLOBAL_SCALARS:], scalar[:, LAYOUT["score_diff"] :])


def test_the_belief_read_subsample_is_fixed(belief_corpus):
    slogs = sorted(belief_corpus.glob("*.slog"))
    picked = belief_read.positions(slogs, count=5)
    assert sum(len(games) for _, games, _ in picked) == 5
    again = belief_read.positions(slogs, count=5)
    for (p, g, t), (q, h, u) in zip(picked, again, strict=True):
        assert p == q and (g == h).all() and (t == u).all()


def test_the_belief_read_reports_each_way(belief_corpus):
    torch.manual_seed(0)
    model = ValueNetModel(_shape("transformer")).eval()
    slogs = sorted(belief_corpus.glob("*.slog"))
    m = belief_read.read(model, slogs, torch.device("cpu"))
    # Fewer rows than the subsample's size: every one is read.
    assert m["eval_belief_read_rows"] == sum(len(g) for _, g, _ in belief_read.positions(slogs))
    ways = [m[f"eval_belief_read_{way}"] for way in ("belief", "known", "drawn")]
    assert all(0 < w < 10 for w in ways)
    # An untrained model reads the three rows of a position differently.
    assert len(set(ways)) == 3


def _game_metadata(path: Path) -> np.ndarray:
    header = ffi.struct_dtype("SlogFileHeader")
    num_games = int(np.fromfile(path, header, count=1)[0]["num_games"])
    return np.fromfile(
        path, ffi.struct_dtype("SlogGameMetadata"), count=num_games, offset=header.itemsize
    )


def test_win_table_features_match_the_engines_fitting_samples(corpus):
    """The value network row at turn s and the engine's fitting sample at turn s + 1
    are the same position, seen by the side to move there; their win table
    cells must agree."""
    path = sorted(corpus.glob("*.slog"))[0]
    samples = ffi.win_table_samples(path)
    games, turns, expected = [], [], []
    offset = 0
    for g, meta in enumerate(_game_metadata(path)):
        first = max(2, int(meta["eligible_begin"]) + 1)  # sim/win_table_feature.cpp
        for s in range(int(meta["eligible_begin"]), int(meta["eligible_end"])):
            if first <= s + 1 < meta["num_turns"]:
                games.append(g)
                turns.append(s)
                expected.append(samples[offset + s + 1 - first]["feature"])
        offset += max(int(meta["num_turns"]) - first, 0)
    assert offset == len(samples) and len(games) >= 10
    rows = ffi.decode_rows(path, np.array(games), np.array(turns), post_move=True, task=TASK)
    spatial = int(np.prod(ffi.task_input_shapes(TASK)[0].dims))
    scalar = rows[:, spatial : spatial + ffi.task_input_shapes(TASK)[1].dims[0]]
    got = evaluation.win_table_features(scalar)
    expected = np.array(expected)
    np.testing.assert_array_equal(got["tiles_unseen"], expected["tiles_unseen"])
    np.testing.assert_array_equal(got["spread"], expected["spread"])


@pytest.mark.parametrize("trunk", TRUNKS)
def test_epoch_and_eval(batches, corpus, tmp_path, trunk):
    torch.manual_seed(0)
    model = ValueNetModel(_shape(trunk))
    table = tmp_path / "table.csv"
    samples = win_table.read_samples(sorted(corpus.glob("*.slog")))
    win_table.write(table, win_table.fit(samples), {"test": True})
    cpu = torch.device("cpu")
    params = value_net.ValueNetParams()
    # One batch, fitted for a few steps: the conv trunk's CPU bf16 autocast
    # makes every step cost.
    batch = batches[:1]
    before = evaluation.evaluate(model, iter(batch), cpu, table, win_table.MACONDO_WIN_TABLE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(3):
        result = run_epoch(model, optimizer, iter(batch), cpu, unit.loss_config(params))
        assert np.isfinite(result.losses["total"])
    # As the trainer does before every evaluation (optim_arm.eval_mode): three
    # steps leave the conv trunk's running statistics near their initial values.
    recalibrate_batchnorm(model, [(b["input_spatial"], b["input_scalar"]) for b in batch])
    after = evaluation.evaluate(model, iter(batch), cpu, table, win_table.MACONDO_WIN_TABLE)
    assert after["eval_wld_nll"] < before["eval_wld_nll"]
    assert after["eval_ownership_nll"] < before["eval_ownership_nll"]
    assert np.isfinite(after["eval_points_rmse"]) and after["eval_points_var_ratio"] > 0
    # The test games all stall, so the going-out head has one class to learn.
    assert after["eval_going_out_nll"] < before["eval_going_out_nll"]
    assert np.isfinite(after["eval_end_points_rmse"]) and after["eval_end_points_var_ratio"] > 0
    # The tables do not train: their read is the same before and after.
    for key in ("eval_wintable_logloss", "eval_wintable_macondo_logloss"):
        assert after[key] == before[key] and 0 < after[key] < 1


@pytest.mark.parametrize("trunk", TRUNKS)
def test_training_forwards_report_the_norm_input_penalty(batches, trunk):
    """A training forward adds norm_input, which the loss weights into its
    total; an eval forward (what the ONNX export traces) has only the heads."""
    torch.manual_seed(0)
    model = ValueNetModel(_shape(trunk))
    batch = batches[0]
    inputs = (batch["input_spatial"], batch["input_scalar"])
    targets = {k: batch[k] for k in model.target_keys()}
    out = model(*inputs)
    assert out[NORM_INPUT] > 0
    cfg = unit.loss_config(value_net.ValueNetParams())
    heads_only = dataclasses.replace(cfg, lambda_norm_input=0.0)
    losses = model.compute_loss(out, targets, cfg)
    unpenalized = model.compute_loss(out, targets, heads_only)
    assert losses[NORM_INPUT] == out[NORM_INPUT] and NORM_INPUT in model.loss_keys()
    torch.testing.assert_close(
        losses["total"], unpenalized["total"] + cfg.lambda_norm_input * out[NORM_INPUT]
    )
    assert set(model.eval()(*inputs)) == set(model.heads)


def test_the_luck_correction_trains_the_expected_score_against_the_corrected_result(batches):
    """Under expected_score_mse the value loss is the squared error of
    P(W) + P(D)/2 against the result less luck_weight times the row's luck;
    cross-entropy, the default, ignores the luck."""
    torch.manual_seed(0)
    model = ValueNetModel(_shape("conv"))
    batch = batches[0]
    with torch.no_grad():
        out = model(batch["input_spatial"], batch["input_scalar"])
    targets = {k: batch[k].clone() for k in model.target_keys()}
    targets["luck"] = torch.linspace(-0.3, 0.3, len(targets["luck"]))[:, None]
    probs = torch.softmax(out["wld"].float(), dim=1)
    expected = probs[:, 0] + 0.5 * probs[:, 1]
    result = targets["wld"][:, 0] + 0.5 * targets["wld"][:, 1]
    cfg = unit.loss_config(value_net.ValueNetParams())
    ce = model.compute_loss(out, targets, cfg)["wld"]
    torch.testing.assert_close(ce, F.cross_entropy(out["wld"], targets["wld"]))
    for weight in (0.0, 1.0):
        mse = dataclasses.replace(cfg, wld_loss=EXPECTED_SCORE_MSE, luck_weight=weight)
        want = ((expected - (result - weight * targets["luck"][:, 0])) ** 2).mean()
        torch.testing.assert_close(model.compute_loss(out, targets, mse)["wld"], want)


def test_luck_metrics_bound_the_noise_the_correction_removes():
    """The corrected error is lower by the noise variance removed, and the
    lower bound divides that by the raw error; rows without luck report none."""
    outcome = np.array([1.0, 0.0, 1.0, 0.0])
    luck = np.array([0.2, -0.1, -0.2, 0.1])
    expected = np.full(4, 0.5)
    m = evaluation.luck_metrics({"outcome": outcome, "luck": luck, "expected": expected})
    assert m["eval_target_var_raw"] == pytest.approx(0.25)
    assert m["eval_target_var_luck"] == pytest.approx(np.var(outcome - luck))
    assert m["eval_model_mse_raw"] == pytest.approx(0.25)
    assert m["eval_model_mse_luck"] == pytest.approx(np.mean((0.5 - outcome + luck) ** 2))
    cut = (m["eval_model_mse_raw"] - m["eval_model_mse_luck"]) / m["eval_model_mse_raw"]
    assert m["eval_luck_noise_cut_min"] == pytest.approx(cut)
    assert evaluation.luck_metrics({"outcome": outcome, "luck": np.zeros(4)}) == {}


def test_the_correction_reads_the_draw_networks_luck_when_told_to(batches):
    torch.manual_seed(0)
    model = ValueNetModel(_shape("conv"))
    batch = batches[0]
    with torch.no_grad():
        out = model(batch["input_spatial"], batch["input_scalar"])
    targets = {k: batch[k].clone() for k in model.target_keys()}
    targets["luck"] = torch.full_like(targets["luck"], 0.2)
    targets["luck_network"] = torch.full_like(targets["luck_network"], -0.2)
    cfg = dataclasses.replace(
        unit.loss_config(value_net.ValueNetParams()), wld_loss=EXPECTED_SCORE_MSE, luck_weight=1.0
    )
    by_baseline = model.compute_loss(out, targets, cfg)["wld"]
    by_network = model.compute_loss(out, targets, dataclasses.replace(cfg, luck_source="network"))
    assert not torch.isclose(by_baseline, by_network["wld"])


def test_luck_reads_add_the_networks_where_it_rated():
    outcome = np.array([1.0, 0.0, 1.0, 0.0])
    rows = {
        "outcome": outcome,
        "expected": np.full(4, 0.5),
        "luck": np.array([0.2, -0.1, -0.2, 0.1]),
        "luck_network": np.array([0.3, -0.2, -0.1, 0.1]),
    }
    reads = evaluation.luck_reads(rows)
    network = evaluation.luck_metrics(rows | {"luck": rows["luck_network"]})
    assert reads["eval_luck_noise_cut_min_network"] == network["eval_luck_noise_cut_min"]
    assert "eval_target_var_raw_network" not in reads
    same = evaluation.luck_reads(rows | {"luck_network": rows["luck"]})
    assert not any(k.endswith("_network") for k in same)


def test_the_luck_weight_needs_the_expected_score_loss():
    with pytest.raises(ParamsError, match="expected_score_mse"):
        value_net.ValueNetParams(luck_weight=0.5)
    with pytest.raises(ParamsError, match="wld_loss"):
        value_net.ValueNetParams(wld_loss="hinge")
    value_net.ValueNetParams(wld_loss=EXPECTED_SCORE_MSE, luck_weight=1.0)


def test_square_points_loss_reads_only_empty_squares():
    """The mean fits the points and the variance the squared deviation from
    the mean, on empty squares only: a filled square's prediction is free."""
    fate = torch.full((1, 15, 15), 4.0)
    fate[0, 0, :2] = FILLED
    points = torch.zeros(1, 15, 15)
    points[0, 1, 1] = 30.0
    pred = torch.zeros(1, 2, 15, 15)
    pred[0, 0, 1, 1] = 30.0 / POINTS_SCALE  # exact mean where it scores
    pred[0, 1] = 0.0  # zero variance, also exact: every mean is right
    pred[0, :, 0, :2] = 9.0  # filled squares: wrong, and ignored
    targets = {"ownership": fate, "square_points": points}
    cfg = unit.loss_config(value_net.ValueNetParams())
    reported = SquarePointsHead(8).loss({"square_points": pred}, targets, cfg).reported
    assert reported["square_points_mean"] == 0 and reported["square_points_var"] == 0
    pred[0, 0, 1, 1] = 0.0  # miss the 30 points by 0.3 (scaled)
    reported = SquarePointsHead(8).loss({"square_points": pred}, targets, cfg).reported
    empty = 225 - 2
    assert reported["square_points_mean"].item() == pytest.approx(0.3**2 / empty)
    assert reported["square_points_var"].item() == pytest.approx(0.3**4 / empty)


def test_ownership_loss_and_square_sums_read_only_empty_squares():
    """The training cross-entropy and the eval's per-row sums average and sum
    over the empty squares; a filled square's confidently wrong prediction
    counts for nothing."""
    fate = torch.full((1, 15, 15), 4.0)
    fate[0, 0, :2] = FILLED
    points = torch.zeros(1, 15, 15)
    points[0, 1, 1] = 30.0
    logits = torch.zeros(1, 5, 15, 15)
    logits[0, 1:, 0, :2] = 50.0  # filled squares: every class but 0, gathered there
    square_points = torch.zeros(1, 2, 15, 15)
    square_points[0, 1] = 1.0 / POINTS_SCALE**2  # variance of 1 point squared
    square_points[0, :, 0, :2] = 9.0
    targets = {"ownership": fate, "square_points": points}
    cfg = unit.loss_config(value_net.ValueNetParams())
    ce = OwnershipHead(8).loss({"ownership": logits}, targets, cfg).reported["ownership"]
    assert ce.item() == pytest.approx(np.log(5))
    out = {"ownership": logits, "square_points": square_points}
    sums = evaluation._square_sums(out, targets)
    empty = 225 - 2
    assert sums["empty_squares"][0] == empty
    assert sums["own_nll_sum"][0] == pytest.approx(empty * np.log(5))
    assert sums["points_sq_err_sum"][0] == pytest.approx(30.0**2)
    assert sums["points_var_sum"][0] == pytest.approx(empty * 1.0)


def test_end_of_game_losses_and_reads_skip_games_cut_short():
    """Both heads' losses and the eval's per-row reads cover only the rows
    whose game reached its end; an unlabelled row's wrong predictions count
    for nothing."""
    going_out = torch.tensor([[0.0], [2.0], [float(UNLABELLED)]])
    end_points = torch.tensor([[16.0], [-7.0], [0.0]])
    logits = torch.zeros(3, 3)
    logits[2, 1] = 50.0  # unlabelled: confidently wrong, ignored
    preds = torch.zeros(3, 2)
    preds[0, 0] = 16.0 / POINTS_SCALE  # exact mean
    preds[1, 1] = (7.0 / POINTS_SCALE) ** 2  # mean 0, variance exact for the miss
    preds[2] = 9.0
    targets = {"going_out": going_out, "end_points": end_points}
    cfg = unit.loss_config(value_net.ValueNetParams())
    ce = GoingOutHead(8).loss({"going_out": logits}, targets, cfg).reported["going_out"]
    assert ce.item() == pytest.approx(np.log(3))
    reported = EndPointsHead(8).loss({"end_points": preds}, targets, cfg).reported
    assert reported["end_points_mean"].item() == pytest.approx(0.07**2 / 2)
    # Row 0's variance should be 0 and is; row 1's squared deviation is 0.07^2.
    assert reported["end_points_var"].item() == pytest.approx(0.0, abs=1e-12)
    rows = evaluation._end_rows({"going_out": logits, "end_points": preds}, targets)
    np.testing.assert_array_equal(rows["end_labelled"], [1.0, 1.0, 0.0])
    np.testing.assert_allclose(rows["going_out_nll"], [np.log(3), np.log(3), 0.0])
    np.testing.assert_allclose(rows["end_sq_err"], [0.0, 49.0, 0.0])
    np.testing.assert_allclose(rows["end_var"], [0.0, 49.0, 0.0], atol=1e-4)


def test_expected_score_logloss():
    outcome = np.array([1.0, 0.5, 0.0])
    loss = evaluation.expected_score_logloss(np.array([0.9, 0.5, 0.1]), outcome)
    np.testing.assert_allclose(loss, [-np.log(0.9), np.log(2), -np.log(0.9)])


def _paths(tmp_path) -> TagPaths:
    return TagPaths("t", TASK, tmp_path)


@pytest.mark.parametrize("key", [trainer.FORMAT_KEY, trainer.LEAVE_VALUES_KEY])
def test_resume_gate_refuses_another_format_or_leave_values(tmp_path, key):
    paths = _paths(tmp_path)
    saved = {trainer.FORMAT_KEY: 1, trainer.LEAVE_VALUES_KEY: "abc"}
    trainer.check_resumable(paths, saved)  # no checkpoint yet
    paths.rolling_checkpoint.parent.mkdir(parents=True)
    torch.save({"config": saved}, paths.rolling_checkpoint)
    trainer.check_resumable(paths, saved)
    with pytest.raises(RuntimeError, match=key):
        trainer.check_resumable(paths, {**saved, key: "other"})


def test_workload_registration_and_hidden_leaves_generation(monkeypatch):
    spec = workloads.get(TASK)
    assert {r.name for r in spec.roles} == {"generate", "train", "match_eval", "backfill"}
    seen = {}

    def fake_generate(ctx, player_spec, face_up_leaves, random_opening_mean):
        seen.update(face_up_leaves=face_up_leaves, random_opening_mean=random_opening_mean)
        return 0

    monkeypatch.setattr(value_net, "generate", fake_generate)

    class Ctx:
        params = value_net.ValueNetParams()

    value_net.run_generate(Ctx())
    assert seen == {"face_up_leaves": False, "random_opening_mean": 0.0}


def test_the_layout_and_gpu_table_make_the_default_arms_queueable():
    params = value_net.ValueNetParams()
    plan = value_net.layout(params, 28, None)
    assert [(p.role, p.threads) for p in plan] == [
        ("train", None),
        ("generate", 28),
        ("match_eval", None),
    ]
    off = dataclasses.replace(params, match_every_generations=0)
    assert [p.role for p in value_net.layout(off, 28, None)] == ["train", "generate"]
    # The trainer's peak, then the belief tool's beside it, cold.
    extra = 0.5 + TRT_WORKSPACE_GB + value_net.TRAINER_GPU_HEADROOM_GB
    for trunk, peak in (("transformer", 1.76), ("conv", 1.01)):
        arm = dataclasses.replace(params, trunk=trunk)
        assert value_net.gpu_need(arm, "train") == pytest.approx(peak + extra)
    assert value_net.gpu_need(params, "generate") == 0.0
    # Unmeasured: a wider model.
    assert value_net.gpu_need(dataclasses.replace(params, width=128), "train") is None
