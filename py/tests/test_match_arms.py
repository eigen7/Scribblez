"""Tests for the match_arms workload: the arms mini-format, params validation,
the runner's per-arm cycle discipline, and the db/figure plumbing."""

import json

import pytest
from scribblez import params as params_mod
from scribblez.dashboard import api, db, match_arms_api
from scribblez.match_eval import arms as arms_runner
from scribblez.match_eval.harness import RoundResult
from scribblez.params import ParamsError
from scribblez.workloads import resolve
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.match_arms import SPEC, MatchArmsParams, complete, parse_arms
from scribblez.workloads.worker import WorkerStopped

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


def _scripted_round(calls, score_by_spec):
    """A play_round stand-in recording (player0_spec, seed) and returning each
    pair at a fixed score for that spec."""

    def fake_round(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir):
        calls.append((spec0, seed))
        slog_dir.mkdir(parents=True, exist_ok=True)
        (slog_dir / f"{seed}.slog").write_text("")
        score = score_by_spec[spec0]
        wins = num_pairs * 2 if score == 1.0 else 0
        losses = num_pairs * 2 if score == 0.0 else 0
        draws = num_pairs * 2 - wins - losses
        return RoundResult([score] * num_pairs, wins=wins, draws=draws, losses=losses)

    return fake_round


def test_runner_measures_every_arm_with_shared_seeds(tmp_path, monkeypatch):
    calls = []
    scores = {"--type=greedy --name=A": 1.0, "--type=sim --top-k=4": 0.5}
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls, scores))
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
    assert rows[1]["score"] == 0.5
    assert rows[1]["pair_counts"] == [0, 0, 4, 0, 0]


def test_runner_skips_measured_arms_and_exits_when_done(tmp_path, monkeypatch):
    calls = []
    scores = {"--type=greedy --name=A": 1.0, "--type=sim --top-k=4": 0.5}
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls, scores))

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


def test_runner_keeps_each_arms_games_and_drops_a_discarded_attempts(tmp_path, monkeypatch):
    calls = []
    scores = {"--type=greedy --name=A": 1.0, "--type=sim --top-k=4": 0.5}
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls, scores))
    ctx = _ctx(tmp_path, monkeypatch)
    # A file left by an attempt at 'a' that was stopped before its row landed.
    stale = ctx.tag_paths().arm_games_dir("a") / "stale.slog"
    stale.parent.mkdir(parents=True)
    stale.write_text("")

    assert arms_runner.run(ctx) == 0

    for arm in ("a", "b"):
        games = sorted(p.name for p in ctx.tag_paths().arm_games_dir(arm).iterdir())
        assert games == ["1.slog", "3.slog"]  # one file per round in the fake


def test_runner_tallies_an_arm_in_play_and_replays_a_stopped_one(tmp_path, monkeypatch):
    calls = []
    scores = {"--type=greedy --name=A": 1.0, "--type=sim --top-k=4": 0.5}
    scripted = _scripted_round(calls, scores)

    def stop_after_one_round(*args, **kwargs):
        if len(calls) == 1:
            raise WorkerStopped
        return scripted(*args, **kwargs)

    monkeypatch.setattr(arms_runner.harness, "play_round", stop_after_one_round)
    ctx = _ctx(tmp_path, monkeypatch)
    assert arms_runner.run(ctx) == 0

    # Stopped after a's first round: its tally shows, and it is not measured.
    conn = db.connect(ctx.tag_paths().dashboard_db)
    tally = db.read_match_arm_progress(conn)["a"]
    assert (tally["pairs_done"], tally["pairs_total"], tally["games"]) == (2, 4, 4)
    assert tally["score"] == 1.0
    assert db.read_all_match_arms(conn) == []

    # The restart replays a from its first seed; finished arms keep no tally.
    monkeypatch.setattr(arms_runner.harness, "play_round", scripted)
    assert arms_runner.run(_ctx(tmp_path, monkeypatch)) == 0
    assert [c[1] for c in calls[1:3]] == [1, 3]
    assert db.read_match_arm_progress(conn) == {}
    assert [r["arm"] for r in db.read_all_match_arms(conn)] == ["a", "b"]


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
