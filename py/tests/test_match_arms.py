"""Tests for the match_arms workload: the arms mini-format, params validation,
the runner's per-arm cycle discipline, and the db/figure plumbing."""

import json

import numpy as np
import pytest
from scribblez import params as params_mod
from scribblez.dashboard import api, db, match_arms_api, plots
from scribblez.ffi import struct_dtype
from scribblez.match_eval import arms as arms_runner
from scribblez.match_eval.harness import RoundResult
from scribblez.params import ParamsError
from scribblez.sim_evidence.slog_meta import GAME_METADATA, SLOG_MAGIC
from scribblez.workloads import resolve
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.match_arms import (
    SPEC,
    MatchArmsParams,
    complete,
    parse_arms,
    progress,
)
from scribblez.workloads.worker import WorkerFatal, WorkerStopped

# ---------------------------------------------------------------------------
# The arms mini-format
# ---------------------------------------------------------------------------


def test_parse_arms_splits_on_the_first_equals_only():
    # Player specs are full of '='; only the first one separates the name.
    text = "k5=--type=neural-sim --model=m.onnx --sim-top-k=5; base=--type=sim --top-k=10"
    parsed = parse_arms(text)
    assert [(a.name, a.player_spec) for a in parsed] == [
        ("k5", "--type=neural-sim --model=m.onnx --sim-top-k=5"),
        ("base", "--type=sim --top-k=10"),
    ]


def test_parse_arms_tolerates_whitespace_and_trailing_semicolon():
    parsed = parse_arms("  a = --type=greedy ;  b = --type=sim ; ")
    assert [a.name for a in parsed] == ["a", "b"]


def test_parse_arms_allows_the_default_empty_experiment():
    # Params must stay default-constructible (the registry-wide contract test
    # constructs every workload's params from defaults), so "" parses to an
    # empty experiment rather than raising.
    assert parse_arms("") == []


@pytest.mark.parametrize(
    "text",
    [
        "a=--type=greedy; a=--type=sim",  # duplicate name
        "--type=greedy",  # forgotten name: would parse as name "--type"
        "a=",  # empty spec
        "=--type=greedy",  # empty name
    ],
)
def test_parse_arms_rejects_malformed_input(text):
    with pytest.raises(ParamsError):
        parse_arms(text)


# ---------------------------------------------------------------------------
# Params validation (at task creation, not in the runner)
# ---------------------------------------------------------------------------


def test_params_validate_accepts_a_good_experiment():
    p = params_mod.validate(MatchArmsParams, {"arms": "a=--type=greedy; b=--type=sim", "seed": 7})
    assert [a.name for a in parse_arms(p.arms)] == ["a", "b"]


@pytest.mark.parametrize(
    "raw",
    [
        {"arms": "a=--type=greedy; a=--type=sim"},
        {"arms": "a=--type=greedy", "seed": 0},
        {"arms": "a=--type=greedy", "pairs_per_arm": 0},
        {"arms": "a=--type=greedy", "round_pairs": 0},
    ],
)
def test_params_validate_rejects_bad_experiments(raw):
    with pytest.raises(ParamsError):
        params_mod.validate(MatchArmsParams, raw)


# ---------------------------------------------------------------------------
# Queue layout
# ---------------------------------------------------------------------------


def test_layout_is_one_arms_slot_with_an_unmeasured_gpu_need():
    # Unmeasured, so placement asks for the queue entry's memory override.
    plan = resolve(SPEC.layout)(MatchArmsParams(arms="a=--type=greedy"), 28, None)
    assert [(p.role, p.threads, p.gpu_gb) for p in plan] == [("arms", None, None)]


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------

_ARMS = "a=--type=greedy --name=A; b=--type=sim --top-k=4"


def _ctx(tmp_path, monkeypatch, max_cycles=0, **param_overrides) -> WorkerContext:
    from cloud.sinks import LocalSink

    params = MatchArmsParams(
        **{"arms": _ARMS, "pairs_per_arm": 4, "round_pairs": 2, **param_overrides}
    )
    paths = SPEC.paths("t", mount_root=tmp_path)
    return WorkerContext(
        spec=SPEC,
        role=SPEC.role("arms"),
        tag="t",
        params=params,
        worker_id="w0",
        threads=2,
        max_cycles=max_cycles,
        sink=LocalSink(paths.root),
        mount_root=tmp_path,
    )


def _write_slog(path, games: list[tuple[int, tuple[int, int], tuple[int, int]]]):
    """A .slog holding just the header and per-game metadata the runner reads:
    (seed, (seat0 player, seat1 player), (seat0 score, seat1 score)) a game."""
    header = np.zeros(1, struct_dtype("SlogFileHeader"))
    header["magic"] = SLOG_MAGIC
    header["num_games"] = len(games)
    metas = np.zeros(len(games), GAME_METADATA)
    for m, (seed, players, scores) in zip(metas, games, strict=True):
        m["seed"], (m["seat0_player"], m["seat1_player"]) = seed, players
        m["final_score_p0"], m["final_score_p1"] = scores
    path.write_bytes(header.tobytes() + metas.tobytes())


def _scripted_round(calls, score_by_spec):
    """A play_round stand-in recording (player0_spec, seed) and writing one
    .slog of `num_pairs` pairs in which the arm (player 0) wins both games, draws
    both, or loses both, as its spec's pair score says."""

    def fake_round(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir):
        calls.append((spec0, seed))
        own = {1.0: 400, 0.5: 350, 0.0: 300}[score_by_spec[spec0]]
        games = []
        for i in range(num_pairs):
            deal = 1000 * seed + i
            games += [(deal, (0, 1), (own, 350)), (deal, (1, 0), (350, own))]
        slog_dir.mkdir(parents=True, exist_ok=True)
        _write_slog(slog_dir / f"{seed}.slog", games)
        return RoundResult([], wins=0, draws=0, losses=0)  # the runner reads the .slog

    return fake_round


def _stopping_after(rounds: int, scripted):
    """`scripted`, stopped (as by SIGTERM) when asked for round `rounds` + 1,
    after that round has written part of its games."""
    played = []

    def fake_round(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir):
        if len(played) == rounds:
            slog_dir.mkdir(parents=True, exist_ok=True)
            (slog_dir / "partial.slog").write_bytes(b"")
            raise WorkerStopped
        played.append(seed)
        return scripted(
            spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir
        )

    return fake_round


_SCORES = {"--type=greedy --name=A": 1.0, "--type=sim --top-k=4": 0.5}


def test_runner_measures_every_arm_with_shared_seeds(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls, _SCORES))
    ctx = _ctx(tmp_path, monkeypatch)

    assert arms_runner.run(ctx) == 0

    # Both arms played their full budget, in declared order, from the SAME
    # seed schedule -- the cross-arm CRN discipline.
    assert [c[0] for c in calls[:2]] == ["--type=greedy --name=A"] * 2
    assert [c[1] for c in calls[:2]] == [1, 3]
    assert [c[1] for c in calls[2:]] == [1, 3]

    rows = db.read_all_match_arms(db.connect(ctx.tag_paths().dashboard_db))
    assert [r["arm"] for r in rows] == ["a", "b"]
    assert rows[0]["score"] == 1.0 and rows[0]["games"] == 8  # 4 pairs = 8 games
    assert (rows[0]["wins"], rows[0]["draws"], rows[0]["losses"]) == (8, 0, 0)
    assert rows[1]["score"] == 0.5
    assert rows[1]["pair_counts"] == [0, 0, 4, 0, 0]


def test_runner_records_stats_every_round(tmp_path, monkeypatch):
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round([], _SCORES))
    ctx = _ctx(tmp_path, monkeypatch)
    assert arms_runner.run(ctx) == 0
    record = json.loads((ctx.tag_paths().root / "stats" / "w0.json").read_text())
    assert (record["cycles_total"], record["units_total"]) == (4, 16)  # 2 arms x 2 rounds
    assert [s["units"] for s in record["recent"]] == [4, 4, 4, 4]


def test_runner_skips_measured_arms_and_exits_when_done(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls, _SCORES))

    # First run measures only arm 'a' (one cycle); the rerun -- the
    # reconciler's respawn -- resumes at 'b', then a third run is a no-op.
    ctx = _ctx(tmp_path, monkeypatch, max_cycles=1)
    assert arms_runner.run(ctx) == 0
    assert {c[0] for c in calls} == {"--type=greedy --name=A"}

    ctx = _ctx(tmp_path, monkeypatch)
    assert arms_runner.run(ctx) == 0
    rows = db.read_all_match_arms(db.connect(ctx.tag_paths().dashboard_db))
    assert [r["arm"] for r in rows] == ["a", "b"]

    before = len(calls)
    assert arms_runner.run(_ctx(tmp_path, monkeypatch)) == 0
    assert len(calls) == before  # nothing left: no matches played


def test_runner_resumes_a_stopped_arm_at_its_first_unsaved_round(tmp_path, monkeypatch):
    calls = []
    scripted = _scripted_round(calls, _SCORES)
    monkeypatch.setattr(arms_runner.harness, "play_round", _stopping_after(1, scripted))
    ctx = _ctx(tmp_path, monkeypatch)
    assert arms_runner.run(ctx) == 0

    # Stopped in a's second round: its first is saved and tallied, the
    # partial round's games are not, and the arm is not measured.
    conn = db.connect(ctx.tag_paths().dashboard_db)
    tally = db.read_match_arm_progress(conn)["a"]
    assert (tally["pairs_done"], tally["pairs_total"], tally["games"]) == (2, 4, 4)
    assert tally["score"] == 1.0
    assert db.read_all_match_arms(conn) == []
    assert [p.name for p in ctx.tag_paths().arm_games_dir("a").iterdir()] == ["1.slog"]

    # The restart plays only a's missing round, on the same deals, and the
    # arm's result covers both rounds; finished arms keep no tally.
    monkeypatch.setattr(arms_runner.harness, "play_round", scripted)
    assert arms_runner.run(_ctx(tmp_path, monkeypatch)) == 0
    assert [c[1] for c in calls] == [1, 3, 1, 3]
    assert db.read_match_arm_progress(conn) == {}
    row = db.read_all_match_arms(conn)[0]
    assert (row["arm"], row["games"], row["score"]) == ("a", 8, 1.0)
    games = sorted(p.name for p in ctx.tag_paths().arm_games_dir("a").iterdir())
    assert games == ["1.slog", "3.slog"]


def test_runner_refuses_saved_games_that_are_not_whole_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round([], _SCORES))
    ctx = _ctx(tmp_path, monkeypatch)
    games_dir = ctx.tag_paths().arm_games_dir("a")
    games_dir.mkdir(parents=True)
    _write_slog(games_dir / "odd.slog", [(7, (0, 1), (400, 350)), (7, (1, 0), (350, 400))])
    # One pair of a two-pair round: resuming would shift every later deal.
    with pytest.raises(WorkerFatal):
        arms_runner.run(ctx)


def test_progress_names_the_arm_in_play(tmp_path, monkeypatch):
    scripted = _scripted_round([], _SCORES)
    monkeypatch.setattr(arms_runner.harness, "play_round", _stopping_after(1, scripted))
    ctx = _ctx(tmp_path, monkeypatch)
    assert arms_runner.run(ctx) == 0
    rows = progress(SPEC, ctx.tag_paths(), ctx.params)
    assert rows == [("arms", "0/2 measured"), ("arm a", "2/4 pairs, score 1.000")]


# ---------------------------------------------------------------------------
# DB + figure plumbing
# ---------------------------------------------------------------------------


def _arm_record(**overrides) -> dict:
    record = {
        "player_spec": "--type=neural-sim --sim-top-k=5",
        "opponent": "--type=sim",
        "games": 80,
        "wins": 44,
        "draws": 2,
        "losses": 34,
        "pair_counts": [4, 8, 12, 10, 6],
        "score": 0.56,
        "ci_half_width": 0.05,
        "elapsed_s": 120.0,
    }
    record.update(overrides)
    return record


def test_match_arm_db_roundtrip(tmp_path):
    conn = db.connect(tmp_path / "dashboard.db")
    db.write_match_arm(conn, "k5", _arm_record())
    db.write_match_arm(conn, "k10", _arm_record(score=0.61))
    # Replaying an arm replaces its row and keeps the original order.
    db.write_match_arm(conn, "k5", _arm_record(score=0.50))
    rows = db.read_all_match_arms(conn)
    assert [r["arm"] for r in rows] == ["k5", "k10"]
    assert rows[0]["score"] == 0.50
    assert rows[0]["pair_counts"] == [4, 8, 12, 10, 6]


def test_complete_once_every_arm_is_measured(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    params = params_mod.validate(MatchArmsParams, {"arms": "k5=--type=greedy; k10=--type=sim"})
    assert not complete(SPEC, paths, params)  # no dashboard.db yet
    paths.dashboard_db.parent.mkdir(parents=True)
    conn = db.connect(paths.dashboard_db)
    db.write_match_arm(conn, "k5", _arm_record())
    assert not complete(SPEC, paths, params)
    db.write_match_arm(conn, "k10", _arm_record())
    assert complete(SPEC, paths, params)


def test_match_arms_figure_is_serializable(tmp_path):
    conn = db.connect(tmp_path / "dashboard.db")
    assert api.build_figure_item(conn, "match_arms", {}, str(tmp_path)) == (None, None)
    db.write_match_arm(conn, "k5", _arm_record())
    db.write_match_arm(conn, "k10", _arm_record(score=0.61))
    item, _structure = api.build_figure_item(conn, "match_arms", {}, str(tmp_path))
    assert item is not None
    assert {"doc", "root_id", "target_id"} <= set(item)


def test_match_arms_chart_shows_an_arm_in_play_before_any_finishes(tmp_path):
    conn = db.connect(tmp_path / "dashboard.db")
    tally = {k: v for k, v in _arm_record().items() if k in match_arms_api._TALLY}
    db.write_match_arm_progress(conn, "search", {**tally, "pairs_done": 25, "pairs_total": 500})
    fig = plots.match_arms_grid(conn)
    assert list(fig.y_range.factors) == ["search"]
    db.write_match_arm(conn, "greedy", _arm_record())
    fig = plots.match_arms_grid(conn)
    # Measured arms come first (the runner plays in declared order), drawn on top.
    assert list(fig.y_range.factors) == ["search", "greedy"]


def test_arms_table_lists_every_declared_arm_by_status(tmp_path):
    params = params_mod.validate(
        MatchArmsParams, {"arms": "k5=--type=greedy; k10=--type=sim; k20=--type=sim --top-k=20"}
    )
    assert [a["status"] for a in match_arms_api.arms_table(None, params)["arms"]] == ["pending"] * 3

    conn = db.connect(tmp_path / "dashboard.db")
    db.write_match_arm(conn, "k5", _arm_record())
    tally = {k: v for k, v in _arm_record(games=10).items() if k in match_arms_api._TALLY}
    db.write_match_arm_progress(conn, "k10", {**tally, "pairs_done": 5, "pairs_total": 200})
    table = match_arms_api.arms_table(conn, params)
    assert table["opponent"] == "--type=sim"
    assert [(a["name"], a["status"]) for a in table["arms"]] == [
        ("k5", "done"),
        ("k10", "partial"),
        ("k20", "pending"),
    ]
    assert table["arms"][0]["wins"] == 44
    assert (table["arms"][1]["pairs_done"], table["arms"][1]["games"]) == (5, 10)


def test_info_falls_back_to_the_frozen_params(tmp_path):
    assert api._frozen_meta(str(tmp_path), SPEC.name, "t") is None
    root = SPEC.paths("t", tmp_path).root
    root.mkdir(parents=True)
    stored = {"params": {"arms": "k5=--type=greedy"}, "created_at": 1700000000.0}
    (root / "task.json").write_text(json.dumps(stored))
    meta = api._frozen_meta(str(tmp_path), SPEC.name, "t")
    assert meta["args"] == {"arms": "k5=--type=greedy"}
    assert meta["created_at"] == 1700000000.0
    assert meta["model_params"] is None
