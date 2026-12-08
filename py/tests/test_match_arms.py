"""Tests for the match_arms workload: the arms mini-format, params validation,
its rounds spread over slots (match_eval/arms_dispatch.py) and played by each
(match_eval/arms.py), and the db/figure plumbing."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from cloud.sinks import LocalSink
from cloud.ssh_transfer import pull_results
from scribblez import params as params_mod
from scribblez.dashboard import api, db, match_arms_api, plots
from scribblez.dashboard.slot_files import LocalSlotFiles, SshSlotFiles
from scribblez.ffi import struct_dtype
from scribblez.match_eval import arms as arms_runner
from scribblez.match_eval import arms_dispatch, arms_report
from scribblez.match_eval.harness import RoundResult
from scribblez.params import ParamsError
from scribblez.paths import DONE_SUFFIX, MATCH_GAMES_DIR
from scribblez.sim_evidence.slog_meta import GAME_METADATA, SLOG_MAGIC
from scribblez.workloads import resolve
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.match_arms import (
    INPUT_DIR,
    SPEC,
    MatchArmsParams,
    complete,
    localized,
    parse_arms,
    progress,
)
from scribblez.workloads.worker import WorkerStats, WorkerStopped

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
        "a/b=--type=greedy",  # a name its files cannot carry
        ".a=--type=greedy",  # a hidden file's name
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
        {"arms": "a=--type=greedy", "round_pairs": 501},  # more games than a .slog holds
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
# Rounds: assigning, playing, recording
# ---------------------------------------------------------------------------

_ARMS = "a=--type=greedy --name=A; b=--type=sim --top-k=4"
_SCORES = {"--type=greedy --name=A": 1.0, "--type=sim --top-k=4": 0.5}
# A pair score -> the arm's score in each of the pair's games (the opponent's is 350).
_OWN_SCORE = {1.0: 400, 0.5: 350, 0.0: 300}


def _params(**overrides) -> MatchArmsParams:
    return MatchArmsParams(**{"arms": _ARMS, "pairs_per_arm": 4, "round_pairs": 2, **overrides})


def _ctx(tmp_path, worker_id="local-0", kind="local", max_cycles=0, **overrides) -> WorkerContext:
    return WorkerContext(
        spec=SPEC,
        role=SPEC.role("arms"),
        tag="t",
        params=_params(**overrides),
        worker_id=worker_id,
        threads=2,
        max_cycles=max_cycles,
        sink=LocalSink(SPEC.paths("t", tmp_path).root),
        mount_root=tmp_path,
        kind=kind,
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header.tobytes() + metas.tobytes())


def _pairs(seed: int, num_pairs: int, own: int) -> list:
    """`num_pairs` mirrored pairs from `seed` in which the arm (player 0)
    scores `own` in each game against the opponent's 350."""
    games = []
    for i in range(num_pairs):
        deal = 1000 * seed + i
        games += [(deal, (0, 1), (own, 350)), (deal, (1, 0), (350, own))]
    return games


def _scripted_round(calls, score_by_spec=_SCORES):
    """A play_round stand-in recording (player0_spec, seed) and writing one
    .slog of `num_pairs` pairs in which the arm wins both games, draws both,
    or loses both, as its spec's pair score says."""

    def fake_round(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir):
        calls.append((spec0, seed))
        score = score_by_spec[spec0]
        _write_slog(slog_dir / f"{seed}.slog", _pairs(seed, num_pairs, _OWN_SCORE[score]))
        return RoundResult([score] * num_pairs, wins=0, draws=0, losses=0)

    return fake_round


def _slots(paths, n: int) -> list[LocalSlotFiles]:
    return [LocalSlotFiles(f"local-{i}", paths.root) for i in range(n)]


def _assigned(paths, worker_id="local-0") -> list[str]:
    folder = paths.match_inbox_dir(worker_id) / arms_runner.ASSIGNED_DIR
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def _tick(paths, params, slots) -> bool:
    return arms_dispatch.tick(SPEC, paths, params, slots)


def _play(ctx):
    """What a slot's worker does with its assignment."""
    assigned = arms_runner.assigned_round(ctx.tag_paths().match_inbox_dir(ctx.worker_id))
    arms_runner.play_assigned(ctx, WorkerStats(ctx), *assigned)


def _deliver(paths, arm: str, first_pair: int, own: int = 400, pairs: int = 2, elapsed=1.0):
    """A round as a worker delivers it, played from seed 1: its games, then
    its record."""
    stem = arms_runner.round_stem(arm, first_pair)
    games = _pairs(1 + first_pair, pairs, own)
    _write_slog(paths.data_dir / MATCH_GAMES_DIR / f"{stem}.slog", games)
    paths.match_results_dir.mkdir(parents=True, exist_ok=True)
    (paths.match_results_dir / f"{stem}.json").write_text(json.dumps({"elapsed_s": elapsed}))


def _mark_played(paths, worker_id: str, name: str):
    token = paths.match_inbox_dir(worker_id) / arms_runner.ASSIGNED_DIR / name
    token.rename(token.with_name(token.name + DONE_SUFFIX))


def test_rounds_go_to_different_slots_the_first_arms_first(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    slots = _slots(paths, 4)
    params = _params(pairs_per_arm=6)  # three rounds an arm

    assert _tick(paths, params, slots)

    assert [_assigned(paths, s.worker_id) for s in slots] == [
        ["000000-a.json"],
        ["000002-a.json"],
        ["000004-a.json"],
        ["000000-b.json"],
    ]
    # A slot holds one unplayed round at a time.
    _tick(paths, params, slots)
    assert sum(len(_assigned(paths, s.worker_id)) for s in slots) == 4


def test_a_slot_gets_its_next_round_while_the_last_is_on_its_way(tmp_path):
    """A remote slot's delivery arrives a collection later: its round stays
    off the other slots meanwhile, and the slot moves on."""
    paths = SPEC.paths("t", tmp_path)
    slots = _slots(paths, 2)
    params = _params()
    _tick(paths, params, slots)
    _mark_played(paths, "local-0", "000000-a.json")

    assert _tick(paths, params, slots)

    assert _assigned(paths, "local-0") == ["000000-a.json.done", "000000-b.json"]
    assert _assigned(paths, "local-1") == ["000002-a.json"]

    # Once the round is recorded its mark goes, at the slot's next listing.
    _deliver(paths, "a", 0)
    _tick(paths, params, slots)
    assert _assigned(paths, "local-0") == ["000000-b.json"]


def test_every_arm_is_measured_on_the_same_deals_over_several_slots(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls))
    paths = SPEC.paths("t", tmp_path)
    slots = _slots(paths, 2)
    ctxs = [_ctx(tmp_path, s.worker_id) for s in slots]
    params = ctxs[0].params

    while _tick(paths, params, slots):
        for ctx in ctxs:
            _play(ctx)

    # Each arm's rounds played from the same seeds, whichever slot had them:
    # the cross-arm CRN discipline.
    assert sorted(calls) == [
        ("--type=greedy --name=A", 1),
        ("--type=greedy --name=A", 3),
        ("--type=sim --top-k=4", 1),
        ("--type=sim --top-k=4", 3),
    ]
    conn = db.connect(paths.dashboard_db)
    rows = db.read_all_match_arms(conn)
    assert [r["arm"] for r in rows] == ["a", "b"]
    assert rows[0]["score"] == 1.0 and rows[0]["games"] == 8  # 4 pairs = 8 games
    assert (rows[0]["wins"], rows[0]["draws"], rows[0]["losses"]) == (8, 0, 0)
    assert rows[0]["player_spec"] == "--type=greedy --name=A"
    assert rows[1]["score"] == 0.5
    assert rows[1]["pair_counts"] == [0, 0, 4, 0, 0]
    assert db.read_match_arm_progress(conn) == {}
    games = sorted(p.name for p in paths.arm_games_dir("a").iterdir())
    assert games == ["pairs_000000.slog", "pairs_000002.slog"]
    assert not any(paths.match_results_dir.iterdir())


def test_a_recorded_round_adds_its_play_time_to_the_arms_tally(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    params = _params()
    _deliver(paths, "a", 2, elapsed=10.0)

    assert _tick(paths, params, [])  # recorded with no slot left running

    conn = db.connect(paths.dashboard_db)
    tally = db.read_match_arm_progress(conn)["a"]
    assert (tally["pairs_done"], tally["pairs_total"], tally["games"]) == (2, 4, 4)
    assert (tally["score"], tally["elapsed_s"]) == (1.0, 10.0)
    assert progress(SPEC, paths, params) == [
        ("arms", "0/2 measured"),
        ("arm a", "2/4 pairs, score 1.000"),
    ]

    _deliver(paths, "a", 0, elapsed=5.0)
    _tick(paths, params, [])

    (row,) = db.read_all_match_arms(conn)
    assert (row["arm"], row["games"], row["elapsed_s"]) == ("a", 8, 15.0)
    assert db.read_match_arm_progress(conn) == {}


def test_a_round_delivered_twice_keeps_its_first_copy(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    params = _params()
    _deliver(paths, "a", 0, own=400, elapsed=10.0)
    _tick(paths, params, [])
    _deliver(paths, "a", 0, own=300, elapsed=7.0)

    _tick(paths, params, [])

    tally = db.read_match_arm_progress(db.connect(paths.dashboard_db))["a"]
    assert (tally["score"], tally["elapsed_s"]) == (1.0, 10.0)
    assert not any((paths.data_dir / MATCH_GAMES_DIR).iterdir())
    assert not any(paths.match_results_dir.iterdir())


@pytest.mark.parametrize("damage", ["record", "games", "pairs"])
def test_an_unreadable_round_is_quarantined_and_falls_due_again(tmp_path, damage):
    paths = SPEC.paths("t", tmp_path)
    slots = _slots(paths, 1)
    params = _params()
    _tick(paths, params, slots)
    _deliver(paths, "a", 0, pairs=1 if damage == "pairs" else 2)
    if damage == "record":
        (paths.match_results_dir / "000000-a.json").write_text("not json")
    if damage == "games":
        (paths.data_dir / MATCH_GAMES_DIR / "000000-a.slog").unlink()
    _mark_played(paths, "local-0", "000000-a.json")

    assert _tick(paths, params, slots)

    assert (paths.match_results_dir / "000000-a.bad").is_file()
    assert not paths.arm_games_dir("a").exists()
    assert _assigned(paths, "local-0") == ["000000-a.json"]


def test_the_tick_leaves_an_idle_tag_alone(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    assert _tick(paths, _params(), [])
    assert not paths.dashboard_db.exists()


def test_nothing_is_owed_once_every_round_is_recorded(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    params = _params(arms="a=--type=greedy", pairs_per_arm=3)  # rounds of 2 pairs, then 1
    _deliver(paths, "a", 0)
    assert _tick(paths, params, [])
    _deliver(paths, "a", 2, pairs=1)

    assert not _tick(paths, params, _slots(paths, 1))

    (row,) = db.read_all_match_arms(db.connect(paths.dashboard_db))
    assert (row["arm"], row["games"]) == ("a", 6)
    assert _assigned(paths, "local-0") == []


def test_the_worker_plays_its_round_from_the_rounds_seed_and_delivers_it(tmp_path, monkeypatch):
    played = []

    def fake_round(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir):
        played.append((spec0, spec1, num_pairs, seed, face_up_leaves))
        _write_slog(slog_dir / "x.slog", _pairs(seed, num_pairs, 400))
        return RoundResult([1.0] * num_pairs, wins=2 * num_pairs, draws=0, losses=0)

    monkeypatch.setattr(arms_runner.harness, "play_round", fake_round)
    paths = SPEC.paths("t", tmp_path)
    slots = _slots(paths, 3)
    ctx = _ctx(tmp_path, "local-2", pairs_per_arm=5, seed=7, opponent="--type=hasty")
    _tick(paths, ctx.params, slots)  # local-2 holds a's last round, of one pair

    _play(ctx)

    assert played == [("--type=greedy --name=A", "--type=hasty", 1, 11, True)]
    assert (paths.data_dir / MATCH_GAMES_DIR / "000004-a.slog").is_file()
    record = json.loads((paths.match_results_dir / "000004-a.json").read_text())
    assert record["elapsed_s"] >= 0
    assert _assigned(paths, "local-2") == ["000004-a.json.done"]
    stats = json.loads((paths.root / "stats" / "local-2.json").read_text())
    assert (stats["cycles_total"], stats["units_total"]) == (1, 2)


def test_an_interrupted_round_stays_assigned_and_replays_from_its_seed(tmp_path, monkeypatch):
    def stopped(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves, slog_dir):
        _write_slog(slog_dir / "partial.slog", _pairs(seed, 1, 400))
        raise WorkerStopped

    monkeypatch.setattr(arms_runner.harness, "play_round", stopped)
    paths = SPEC.paths("t", tmp_path)
    slots = _slots(paths, 2)
    _tick(paths, _params(), slots)
    ctx = _ctx(tmp_path, "local-1")

    assert arms_runner.run(ctx) == 0

    assert _assigned(paths, "local-1") == ["000002-a.json"]
    assert not paths.match_results_dir.exists()

    calls = []
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round(calls))
    assert arms_runner.run(_ctx(tmp_path, "local-1", max_cycles=1)) == 0
    assert calls == [("--type=greedy --name=A", 3)]
    # The stopped round's partial games were discarded, not delivered with it.
    games = arms_report.read_games_file(paths.data_dir / MATCH_GAMES_DIR / "000002-a.slog")
    assert len(games) == 4


class _Container:
    """An ssh machine whose one container's filesystem is the local machine's:
    the commands the controller sends it run here."""

    def read_from_container(self, container: str, command: list[str], timeout=None) -> bytes:
        return subprocess.run(command, capture_output=True, check=True).stdout

    def exec_in_container(self, container: str, command: list[str]):
        subprocess.run(command, check=True)

    def write_to_container(self, container: str, command: list[str], src):
        subprocess.run(command, input=Path(src).read_bytes(), check=True)


def test_a_remote_slots_round_reaches_the_controller_through_a_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(arms_runner.harness, "play_round", _scripted_round([]))
    paths = SPEC.paths("t", tmp_path / "controller")
    remote = _ctx(tmp_path / "container", "ssh-0", kind="ssh")
    remote_root = remote.tag_paths().root
    machine = _Container()
    slot = SshSlotFiles("ssh-0", machine, "c", str(remote_root))

    _tick(paths, remote.params, [slot])
    _play(remote)
    pull_results(
        machine,
        "c",
        remote_root=str(remote_root),
        local_root=paths.root,
        data_dirs=[f"data/{d}" for d in SPEC.collected_dirs],
    )
    _tick(paths, remote.params, [slot])

    assert (paths.arm_games_dir("a") / "pairs_000000.slog").is_file()
    assert db.read_match_arm_progress(db.connect(paths.dashboard_db))["a"]["pairs_done"] == 2
    assert _assigned(remote.tag_paths(), "ssh-0") == ["000002-a.json"]


def test_inputs_are_the_files_the_player_specs_name(tmp_path):
    params = params_mod.validate(
        MatchArmsParams,
        {
            "arms": "a=--type=x --model=/m/a.onnx; b=--type=y --rack /m/r.onnx --name=b",
            "opponent": "--type=z --value-model=/m/v.onnx --model=/m/a.onnx",
        },
    )
    assert resolve(SPEC.role("arms").inputs)(params, tmp_path) == {
        f"{INPUT_DIR}/m/a.onnx": Path("/m/a.onnx"),
        f"{INPUT_DIR}/m/r.onnx": Path("/m/r.onnx"),
        f"{INPUT_DIR}/m/v.onnx": Path("/m/v.onnx"),
    }


def test_a_remote_slot_plays_the_named_files_from_their_staged_copies(tmp_path):
    spec = "--type=x --model=/nowhere/m.onnx --leaf /nowhere/l.onnx --name='a b'"
    remote = _ctx(tmp_path, kind="ssh")
    root = remote.tag_paths().root
    for name in ("m.onnx", "l.onnx"):
        staged = root / INPUT_DIR / "nowhere" / name
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_text("")
    assert localized(remote, spec) == (
        f"--type=x --model={root}/{INPUT_DIR}/nowhere/m.onnx "
        f"--leaf {root}/{INPUT_DIR}/nowhere/l.onnx '--name=a b'"
    )

    # The controller's own machine reads the files where they are.
    model = tmp_path / "m.onnx"
    model.write_text("")
    assert localized(_ctx(tmp_path), f"--type=x --model={model}") == f"--type=x --model={model}"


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
    query = {"task": SPEC.name, "tag": "t"}
    assert api.build_figure_item(conn, "match_arms", query, str(tmp_path)) == (None, None)
    db.write_match_arm(conn, "k5", _arm_record())
    db.write_match_arm(conn, "k10", _arm_record(score=0.61))
    item, _structure = api.build_figure_item(conn, "match_arms", query, str(tmp_path))
    assert item is not None
    assert {"doc", "root_id", "target_id"} <= set(item)


def test_match_arms_chart_shows_an_arm_in_play_before_any_finishes(tmp_path):
    conn = db.connect(tmp_path / "dashboard.db")
    tally = {k: v for k, v in _arm_record().items() if k in match_arms_api._TALLY}
    db.write_match_arm_progress(conn, "search", {**tally, "pairs_done": 25, "pairs_total": 500})
    fig = plots.match_arms_grid(conn, ["greedy", "search"])
    assert list(fig.y_range.factors) == ["search"]
    db.write_match_arm(conn, "greedy", _arm_record())
    fig = plots.match_arms_grid(conn, ["greedy", "search"])
    # The first declared arm is drawn on top.
    assert list(fig.y_range.factors) == ["search", "greedy"]


def test_match_arms_chart_keeps_the_declared_order_whatever_finishes_first(tmp_path):
    """Slots play several arms at once, so a later arm can finish first."""
    conn = db.connect(tmp_path / "dashboard.db")
    tally = {k: v for k, v in _arm_record().items() if k in match_arms_api._TALLY}
    db.write_match_arm_progress(conn, "a", {**tally, "pairs_done": 25, "pairs_total": 50})
    db.write_match_arm(conn, "b", _arm_record())
    db.write_match_arm(conn, "unlisted", _arm_record())
    fig = plots.match_arms_grid(conn, ["a", "b"])
    assert list(fig.y_range.factors) == ["unlisted", "b", "a"]


def test_the_chart_reads_the_declared_order_from_the_frozen_params(tmp_path):
    assert match_arms_api.declared_arms("t", str(tmp_path)) == []  # a tag the CLI ran
    root = SPEC.paths("t", tmp_path).root
    root.mkdir(parents=True)
    stored = {"params": {"arms": "z=--type=greedy; a=--type=sim"}}
    (root / "task.json").write_text(json.dumps(stored))
    assert match_arms_api.declared_arms("t", str(tmp_path)) == ["z", "a"]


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
