"""The DeepBot leaf eval task's rows through the FFI (engine
training/leaf_eval_task.h): the DataLoader and decode_rows over .slog files
written by the C++ test_slog_writer binary. The rows are in known mode, their
belief slots empty, unless a belief_fraction puts some in belief mode. The
per-square fates are recomputed from the boards and score differentials of the
game's later rows, and the end-of-game labels against the game's end."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from scribblez import ffi
from scribblez.dataset import SlogDataset
from scribblez.deep_bot_leaf_eval.evaluation import refills_empty_bag
from scribblez.selfplay import hasty_player_spec, run_games
from scribblez.supply_registers import TILE_COUNTS

# This checkout's own binaries, not the primary checkout's -- see the note in
# test_dataloader.py.
_ENGINE_DIR = Path(__file__).resolve().parents[2] / "target" / "engine"
_TASK = "deep_bot_leaf_eval"

N = 15
LETTERS = 26
TILE_KINDS = 27
BLANK_PLANE = 26
CROSS_CHECK0 = 31
SPATIAL_PLANES = CROSS_CHECK0 + 2 * LETTERS
# The per-tile blocks.
MY_LEAVE0, OPP_LEAVE0, UNSEEN0, OPP_TILT0 = 0, 27, 54, 81
# The globals.
SCORE_DIFF, MY_LEAVE_VALUE, OPP_VALUE_MEAN, OPP_VALUE_SD = 108, 109, 110, 111
OPP_TILT_A, OPP_TILT_B, OPP_LENGTH, BELIEF_MODE, POOL_SIZE = 112, 113, 114, 115, 116
BAG0, BAG_BUCKETS = 117, 9  # the bag after both refills: 0 through 7, then 8 or more
SCALARS = BAG0 + BAG_BUCKETS
# Square fates (encoding/square_fates.h).
FILLED, OWN_BINGO, OWN_OTHER, OPP_BINGO, OPP_OTHER, STAYS_EMPTY = -1, 0, 1, 2, 3, 4
# Going out (training/game_end_targets.h).
UNLABELLED, I_GO_OUT, OPP_GOES_OUT, NOBODY_GOES_OUT = -1, 0, 1, 2
# Label offsets after wld (3) and score_diff (1) and the two per-square maps.
GOING_OUT_LABEL, END_POINTS_LABEL = 4 + 2 * N * N, 5 + 2 * N * N
SCORE_DIFF_SCALE = 100.0


def _write_slogs(out_dir: Path, *flags: str) -> list[Path]:
    binary = _ENGINE_DIR / "test_slog_writer"
    if not binary.is_file():
        pytest.skip("test_slog_writer not built -- run py/build.py first")
    subprocess.run([str(binary), str(out_dir), "8", "4", *flags], check=True, capture_output=True)
    return sorted(out_dir.glob("*.slog"))


@pytest.fixture(scope="module")
def slogs(tmp_path_factory) -> list[Path]:
    return _write_slogs(tmp_path_factory.mktemp("slogs"))


@pytest.fixture(scope="module")
def belief_slogs(tmp_path_factory) -> list[Path]:
    """The same games with .belief sidecars under test_slog_writer's stub
    model, two stored draws per turn."""
    return _write_slogs(tmp_path_factory.mktemp("belief_slogs"), "--beliefs=2")


@pytest.fixture(scope="module")
def batch(slogs) -> tuple[np.ndarray, np.ndarray, dict]:
    """(spatial (B, planes, 15, 15), scalar (B, SCALARS), targets), transposed
    rows included."""
    ds = SlogDataset(slogs[0].parent, task=_TASK, apply_symmetry=True)
    b = next(ds.iter_batches(batch_size=256, seed=3))
    return b["input_spatial"].numpy(), b["input_scalar"].numpy(), b


def _occupied(spatial: np.ndarray) -> np.ndarray:
    return spatial[:, :LETTERS].sum(axis=1) > 0


def _sizes(scalar: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row, my leave's, the opponent's and the pool's tile counts."""
    my = scalar[:, MY_LEAVE0:OPP_LEAVE0].sum(axis=1)
    opp = scalar[:, OPP_LEAVE0:UNSEEN0].sum(axis=1)
    return my, opp, scalar[:, UNSEEN0:OPP_TILT0].sum(axis=1) - opp


def test_shapes_cover_the_row():
    inputs = ffi.task_input_shapes(_TASK)
    targets = ffi.task_target_shapes(_TASK)
    assert [(s.name, s.dims) for s in inputs] == [
        ("input_spatial", (SPATIAL_PLANES, N, N)),
        ("input_scalar", (SCALARS,)),
    ]
    assert [(s.name, s.dims) for s in targets] == [
        ("wld", (3,)),
        ("score_diff", (1,)),
        ("ownership", (N, N)),
        ("square_points", (N, N)),
        ("going_out", (1,)),
        ("end_points", (1,)),
        ("searched", (1,)),
    ]
    total = sum(int(np.prod(s.dims)) for s in inputs + targets)
    assert total == ffi.task_row_floats(_TASK)


def test_the_board_my_leave_and_the_unseen_tiles_hold_every_tile_once(batch):
    spatial, scalar, _ = batch
    blanks_on_board = spatial[:, BLANK_PLANE].sum(axis=(1, 2))
    blank_letters = (spatial[:, :LETTERS] * spatial[:, BLANK_PLANE : BLANK_PLANE + 1]).sum(
        axis=(2, 3)
    )
    board = np.concatenate(
        [spatial[:, :LETTERS].sum(axis=(2, 3)) - blank_letters, blanks_on_board[:, None]], axis=1
    )
    mine = scalar[:, MY_LEAVE0:OPP_LEAVE0]
    unseen = scalar[:, UNSEEN0:OPP_TILT0]
    np.testing.assert_array_equal(board + mine + unseen, np.tile(TILE_COUNTS, (len(scalar), 1)))
    # The opponent's leave is among the unseen tiles.
    assert (scalar[:, OPP_LEAVE0:UNSEEN0] <= unseen).all()
    my, opp, pool = _sizes(scalar)
    np.testing.assert_allclose(scalar[:, POOL_SIZE], pool / 100.0, rtol=1e-6)
    np.testing.assert_allclose(scalar[:, OPP_LENGTH], opp / 7.0, rtol=1e-6)
    assert (my <= 7).all() and (opp <= 7).all()


def test_known_mode_leaves_the_belief_slots_empty(batch):
    """The tilt, a, b, the value's SD and the mode flag are belief mode's."""
    _, scalar, _ = batch
    assert (scalar[:, OPP_TILT0:SCORE_DIFF] == 0).all()
    for k in (OPP_VALUE_SD, OPP_TILT_A, OPP_TILT_B, BELIEF_MODE):
        assert (scalar[:, k] == 0).all(), k


def test_a_belief_fraction_puts_that_share_of_rows_in_belief_mode(belief_slogs):
    """test_slog_writer's games never empty the bag, so every row's turn has
    a belief to read."""
    ds = SlogDataset(belief_slogs[0].parent, task=_TASK, apply_symmetry=False, belief_fraction=0.5)
    scalar = np.concatenate([b["input_scalar"].numpy() for b in ds.iter_batches(256, seed=0)])
    mode = scalar[:, BELIEF_MODE]
    assert set(np.unique(mode)) == {0.0, 1.0}
    assert 0.35 < mode.mean() < 0.65
    believed = mode == 1
    # A belief row's tilt is the stub model's, or empty where the model has no
    # belief (before the opponent's first move, an empty leave, a pass); a
    # known row's is empty.
    assert set(np.unique(scalar[believed, OPP_TILT0])) == {0.0, 1.5}
    assert (scalar[~believed, OPP_TILT0:SCORE_DIFF] == 0).all()


def test_a_belief_fraction_needs_the_sidecars(slogs):
    with pytest.raises(OSError, match="belief"):
        SlogDataset(slogs[0].parent, task=_TASK, belief_fraction=0.5)


# test_slog_writer --labels' made-up deal values: the best's two, then the
# other candidate's one (engine apps/test_slog_writer.cpp's kFakeDeals).
FAKE_DEALS = np.array([[0.6, 0.0, 0.4], [0.8, 0.0, 0.2], [0.1, 0.1, 0.8]], dtype=np.float32)


@pytest.fixture(scope="module")
def labeled_slogs(tmp_path_factory) -> list[Path]:
    """The games with .belief sidecars and the first player's made-up
    searches at every fourth of its turns."""
    return _write_slogs(tmp_path_factory.mktemp("labeled_slogs"), "--beliefs=2", "--labels")


def _labeled_turns(slogs: list[Path]) -> int:
    """The labeled turns of the slogs' .labels sidecars (LabelFileHeader's
    num_turns)."""
    return sum(
        int(np.frombuffer(p.with_suffix(".labels").read_bytes()[12:16], dtype="<u4")[0])
        for p in slogs
    )


def _epoch(ds: SlogDataset, **kwargs) -> dict[str, np.ndarray]:
    batches = list(ds.iter_batches(256, seed=0, **kwargs))
    return {k: np.concatenate([b[k].numpy() for b in batches]) for k in ("wld", "searched")}


def test_each_labeled_turn_adds_its_searched_rows(labeled_slogs):
    ds = SlogDataset(
        labeled_slogs[0].parent,
        task=_TASK,
        apply_symmetry=False,
        belief_fraction=0.5,
        rows_per_labeled_turn=3,
        result_mix=0.5,
    )
    turns = _labeled_turns(labeled_slogs)
    assert turns > 0
    rows = _epoch(ds, turns_per_game=1)
    searched = rows["searched"][:, 0] == 1
    assert searched.sum() == 3 * turns
    assert (~searched).sum() == ds.num_games
    # A known-mode row's target is its deal's; a belief-mode row's is its
    # candidate's mean over its deals, the best's mixed half and half with a
    # one-hot game result.
    best_mean = FAKE_DEALS[:2].mean(axis=0)
    allowed = [*FAKE_DEALS, *(0.5 * best_mean + 0.5 * np.eye(3, dtype=np.float32))]
    for wld in rows["wld"][searched]:
        assert any(np.allclose(wld, a, atol=1e-6) for a in allowed), wld


def test_searched_rows_are_none_without_rows_per_labeled_turn(labeled_slogs):
    ds = SlogDataset(labeled_slogs[0].parent, task=_TASK, belief_fraction=0.5)
    assert (_epoch(ds, turns_per_game=1)["searched"] == 0).all()


def test_a_rows_three_readings_differ_only_on_the_opponents_side(belief_slogs):
    """decode_rows' opp_leave: the true leave, the belief, a stored draw."""
    path, games, turns = belief_slogs[0], np.array([0, 0, 1]), np.array([1, 3, 2])
    rows = {
        way: ffi.decode_rows(path, games, turns, task=_TASK, opp_leave=way)
        for way in (ffi.OPP_LEAVE_TRUE, ffi.OPP_LEAVE_BELIEF, 1)
    }
    spatial = SPATIAL_PLANES * N * N
    for way, row in rows.items():
        np.testing.assert_array_equal(row[:, :spatial], rows[ffi.OPP_LEAVE_TRUE][:, :spatial])
        scalar = row[:, spatial:]
        np.testing.assert_array_equal(scalar[:, BELIEF_MODE], way == ffi.OPP_LEAVE_BELIEF)
        unseen = scalar[:, UNSEEN0:OPP_TILT0]
        np.testing.assert_array_equal(
            unseen, rows[ffi.OPP_LEAVE_TRUE][:, spatial:][:, UNSEEN0:OPP_TILT0]
        )
    with pytest.raises(OSError):
        ffi.decode_rows(path, games, turns, task=_TASK, opp_leave=2)  # two draws stored


def test_targets_are_the_movers_outcome(batch):
    _, _, b = batch
    wld = b["wld"].numpy()
    diff = b["score_diff"].numpy()[:, 0]
    np.testing.assert_array_equal(wld.sum(axis=1), 1.0)
    np.testing.assert_array_equal(wld[:, 0] == 1, diff > 0)
    np.testing.assert_array_equal(wld[:, 2] == 1, diff < 0)


def test_first_turn_row_has_no_opponent_leave(slogs):
    """Before the opponent moves, their leave is empty and their whole rack is
    in the pool, which is the leaf the model sees after a bingo too."""
    rows = ffi.decode_rows(slogs[0], np.array([0]), np.array([0]), post_move=True, task=_TASK)
    scalar = rows[0, SPATIAL_PLANES * N * N : SPATIAL_PLANES * N * N + SCALARS]
    assert scalar[OPP_LEAVE0:UNSEEN0].sum() == 0
    assert scalar[OPP_LENGTH] == 0
    assert scalar[OPP_VALUE_MEAN] == 0
    assert scalar[MY_LEAVE0:OPP_LEAVE0].sum() > 0


def _leave_key(sorted_letters: np.ndarray) -> np.ndarray:
    """(k, R) ascending letter indices -> (R,) base-28 keys, unique per leave."""
    key = np.zeros(sorted_letters.shape[1], dtype=np.int64)
    for row in sorted_letters:
        key = key * 28 + row + 1
    return key


def _expected_leave_values(counts: np.ndarray) -> np.ndarray:
    """HastyBot's value of each (R, 27) leave; 0 for one not in the table."""
    arrays = ffi.LeaveValueArrays()
    lengths = counts.sum(axis=1)
    out = np.zeros(len(counts))
    for k in range(1, arrays.max_length + 1):
        rows = np.flatnonzero(lengths == k)
        if len(rows) == 0:
            continue
        codes, values = arrays.of_length(k)
        table_keys = _leave_key(codes // arrays.copies_per_tile)
        letters = np.stack([np.repeat(np.arange(TILE_KINDS), c) for c in counts[rows]])
        wanted = _leave_key(letters.T)
        order = np.argsort(table_keys)
        found = order[np.searchsorted(table_keys, wanted, sorter=order)]
        assert (table_keys[found] == wanted).all()
        out[rows] = values[found]
    return out


def test_leave_values_are_hastybots(batch):
    _, scalar, _ = batch
    for offset, value_index in ((MY_LEAVE0, MY_LEAVE_VALUE), (OPP_LEAVE0, OPP_VALUE_MEAN)):
        counts = scalar[:, offset : offset + TILE_KINDS].astype(np.int64)
        # An empty leave, or a whole rack kept by a pass, is not in the table.
        expected = _expected_leave_values(counts)
        np.testing.assert_allclose(scalar[:, value_index] * 25.0, expected, atol=1e-4)
    assert (scalar[:, MY_LEAVE_VALUE] != 0).any()


def test_format_layout_serves_the_offsets_these_tests_assume():
    layout = ffi.format_layout()["constants"][_TASK]
    assert layout["format_version"] == 3
    expected = {
        "spatial_planes": SPATIAL_PLANES,
        "my_leave0": MY_LEAVE0,
        "opp_leave0": OPP_LEAVE0,
        "unseen0": UNSEEN0,
        "opp_tilt0": OPP_TILT0,
        "score_diff": SCORE_DIFF,
        "my_leave_value": MY_LEAVE_VALUE,
        "opp_leave_value_mean": OPP_VALUE_MEAN,
        "opp_leave_value_sd": OPP_VALUE_SD,
        "opp_tilt_a": OPP_TILT_A,
        "opp_tilt_b": OPP_TILT_B,
        "opp_leave_length": OPP_LENGTH,
        "belief_mode": BELIEF_MODE,
        "pool_size": POOL_SIZE,
        "bag_after_refills0": BAG0,
        "bag_buckets": BAG_BUCKETS,
        "scalar_floats": SCALARS,
    }
    assert {k: layout[k] for k in expected} == expected


@pytest.fixture(scope="module")
def played_games(tmp_path_factory) -> Path:
    """Real HastyBot self-play, whose bags run out (test_slog_writer's short
    games never empty theirs)."""
    if not (_ENGINE_DIR / "play_game").is_file():
        pytest.skip("play_game not built")
    out = tmp_path_factory.mktemp("played")
    run_games(out, 6, threads=1, player_spec=hasty_player_spec(0.0, 10, endgame=True), seed=7)
    return out


def test_the_rows_reach_into_the_endgame(played_games):
    """A rollout stops at a leaf whatever its bag holds, so the rows
    include leaves whose refills empty the bag, down to an empty pool."""
    ds = SlogDataset(played_games, task=_TASK, apply_symmetry=False, num_workers=1)
    scalar = np.concatenate([b["input_scalar"].numpy() for b in ds.iter_batches(256, seed=0)])
    my, opp, pool = _sizes(scalar)
    assert (pool > (7 - opp) + (7 - my)).any()
    assert (pool <= (7 - opp) + (7 - my)).any()
    assert (pool == 0).any()


def test_the_bag_bucket_is_what_both_refills_leave(played_games):
    """The bag one-hot marks the pool less what refills both leaves to 7, 0
    when that exhausts it and 8 for 8 or more, and real games reach both ends.
    (test_gpu_kernels.cpp covers every bucket.)"""
    ds = SlogDataset(played_games, task=_TASK, apply_symmetry=False, num_workers=1)
    scalar = np.concatenate([b["input_scalar"].numpy() for b in ds.iter_batches(256, seed=0)])
    my, opp, pool = _sizes(scalar)
    expected = np.clip(pool - (7 - my) - (7 - opp), 0, BAG_BUCKETS - 1).astype(int)
    one_hot = scalar[:, BAG0 : BAG0 + BAG_BUCKETS]
    np.testing.assert_array_equal(one_hot.sum(axis=1), 1.0)
    np.testing.assert_array_equal(one_hot.argmax(axis=1), expected)
    assert {0, BAG_BUCKETS - 1} <= set(expected)


def test_the_held_out_reads_bag_split_is_the_rows_empty_bag_bucket(played_games):
    """evaluation.refills_empty_bag reads the pool as the unseen tiles less the
    opponent's leave length, not from a slot of its own."""
    ds = SlogDataset(played_games, task=_TASK, apply_symmetry=False, num_workers=1)
    scalar = np.concatenate([b["input_scalar"].numpy() for b in ds.iter_batches(256, seed=0)])
    empty = refills_empty_bag(scalar)
    np.testing.assert_array_equal(empty, scalar[:, BAG0] == 1.0)
    assert empty.any() and not empty.all()


def test_each_game_drops_only_its_last_turn(played_games):
    """The leaf rows are every turn from the eligible region's start but the
    last, which ended the game."""
    header = ffi.struct_dtype("SlogFileHeader")
    expected = 0
    for path in sorted(played_games.glob("*.slog")):
        num_games = int(np.fromfile(path, header, count=1)[0]["num_games"])
        metas = np.fromfile(
            path, ffi.struct_dtype("SlogGameMetadata"), count=num_games, offset=header.itemsize
        )
        begin, turns = metas["eligible_begin"].astype(int), metas["num_turns"].astype(int)
        expected += int(np.maximum(turns - 1 - begin, 0).sum())
    assert SlogDataset(played_games, task=_TASK).num_samples == expected


def test_square_fates_are_consistent(batch):
    """Filled squares carry no fate, a square that stays empty scores nothing,
    each side's moves carry its sign, and a bingo scores its 50-point bonus."""
    spatial, _, b = batch
    fate = b["ownership"].numpy()
    points = b["square_points"].numpy()
    np.testing.assert_array_equal(fate == FILLED, _occupied(spatial))
    assert set(np.unique(fate)) <= {FILLED, OWN_BINGO, OWN_OTHER, OPP_BINGO, OPP_OTHER, STAYS_EMPTY}
    assert (points[(fate == FILLED) | (fate == STAYS_EMPTY)] == 0).all()
    assert (points[(fate == OWN_BINGO) | (fate == OWN_OTHER)] >= 0).all()
    assert (points[(fate == OPP_BINGO) | (fate == OPP_OTHER)] <= 0).all()
    assert (np.abs(points[(fate == OWN_BINGO) | (fate == OPP_BINGO)]) >= 50).all()
    # Short test games leave squares of every kind but bingos.
    assert {OWN_OTHER, OPP_OTHER, STAYS_EMPTY} <= set(np.unique(fate))


def _rows_by_turn(path: Path, game: int, turns: np.ndarray) -> dict[str, np.ndarray]:
    rows = ffi.decode_rows(path, np.full(len(turns), game), turns, post_move=True, task=_TASK)
    spatial_floats = SPATIAL_PLANES * N * N
    labels = rows[:, spatial_floats + SCALARS :]
    return {
        "occupied": rows[:, : LETTERS * N * N].reshape(-1, LETTERS, N, N).sum(axis=1) > 0,
        "diff": np.rint(rows[:, spatial_floats + SCORE_DIFF] * SCORE_DIFF_SCALE),
        "fate": labels[:, 4 : 4 + N * N].reshape(-1, N, N),
        "points": labels[:, 4 + N * N : GOING_OUT_LABEL].reshape(-1, N, N),
        "going_out": labels[:, GOING_OUT_LABEL],
        "end_points": labels[:, END_POINTS_LABEL],
    }


def _game_rows(played_games: Path):
    """Each game's rows at every turn from the eligible region's start but the
    last."""
    header = ffi.struct_dtype("SlogFileHeader")
    for path in sorted(played_games.glob("*.slog")):
        num_games = int(np.fromfile(path, header, count=1)[0]["num_games"])
        metas = np.fromfile(
            path, ffi.struct_dtype("SlogGameMetadata"), count=num_games, offset=header.itemsize
        )
        for game, meta in enumerate(metas):
            turns = np.arange(int(meta["eligible_begin"]), int(meta["num_turns"]) - 1)
            if len(turns) >= 3:
                yield _rows_by_turn(path, game, turns)


def _check_next_move(rows: dict, t: int, k: int):
    """At row t, the squares turn t + k fills carry that move's fate: the
    evaluator's (k even) or the opponent's (k odd), a bingo iff it placed 7
    tiles, and its signed score. A move's score is the sum of the spreads
    before and after it, each seen by its own mover."""
    placed = rows["occupied"][t + k] & ~rows["occupied"][t + k - 1]
    score = rows["diff"][t + k] + rows["diff"][t + k - 1]
    if not placed.any():
        assert score == 0
        return
    mine = k % 2 == 0
    bingo = placed.sum() == 7
    expected = (OWN_BINGO if bingo else OWN_OTHER) if mine else (OPP_BINGO if bingo else OPP_OTHER)
    assert (rows["fate"][t][placed] == expected).all()
    assert (rows["points"][t][placed] == (score if mine else -score)).all()


def test_square_fates_match_the_games_later_moves(played_games):
    checked = 0
    for rows in _game_rows(played_games):
        for t in range(len(rows["diff"]) - 2):
            _check_next_move(rows, t, 1)
            _check_next_move(rows, t, 2)
            checked += 1
    assert checked > 20


def test_end_of_game_labels_follow_the_games_end(played_games):
    """Real games end with a player going out. Every row of a game names the
    same event from its own mover's side, so the class and the sign of the
    points flip between consecutive rows, and the points are twice the
    leftover rack's value, so even and signed by who went out."""
    games = 0
    for rows in _game_rows(played_games):
        going_out, points = rows["going_out"], rows["end_points"]
        assert set(going_out) <= {I_GO_OUT, OPP_GOES_OUT}
        assert (going_out[1:] != going_out[:-1]).all()
        assert (points[1:] == -points[:-1]).all()
        assert (points % 2 == 0).all()
        assert (np.sign(points) == np.where(going_out == I_GO_OUT, 1, -1)).all()
        games += 1
    assert games >= 4


def test_stalled_games_label_nobody_going_out(batch, slogs):
    """test_slog_writer's small-dictionary games all stall with tiles on both
    racks: nobody goes out, and the points, the opponent's leftover value
    minus the mover's, flip sign between a game's consecutive rows."""
    _, _, b = batch
    going_out = b["going_out"].numpy()[:, 0]
    assert (going_out == NOBODY_GOES_OUT).all()
    assert (b["end_points"].numpy() != 0).any()
    header = ffi.struct_dtype("SlogFileHeader")
    meta = np.fromfile(
        slogs[0], ffi.struct_dtype("SlogGameMetadata"), count=1, offset=header.itemsize
    )[0]
    rows = _rows_by_turn(slogs[0], 0, np.arange(int(meta["num_turns"])))
    assert (rows["end_points"][1:] == -rows["end_points"][:-1]).all()
    assert (rows["going_out"] == NOBODY_GOES_OUT).all()
