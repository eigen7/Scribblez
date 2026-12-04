"""Unit tests for the generation scheduler (staging ingest, lifecycle, pacing).

Chunk game-counting is faked (each fake chunk's text is its game count), so the
assignment/completion/gating logic is exercised without the C++ loader.
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from scribblez import workloads
from scribblez.generational import lifecycle, scheduler
from scribblez.paths import POSITION_EVAL, SCHEDULER_STATE_REL, TagPaths
from scribblez.workloads.base import SchedulerHooks
from scribblez.workloads.position_eval import PositionEvalParams


@pytest.fixture
def paths(tmp_path: Path) -> TagPaths:
    return TagPaths("t", POSITION_EVAL, mount_root=tmp_path)


def _chunk_games(chunk: Path) -> int:
    try:
        return int(chunk.read_text())
    except ValueError as e:
        raise OSError(str(e)) from e


def _stage(paths: TagPaths, name: str, games: int):
    paths.staging_dir.mkdir(parents=True, exist_ok=True)
    (paths.staging_dir / f"{name}.slog").write_text(str(games))


class Hooks(SchedulerHooks):
    def __init__(self, paths: TagPaths | None = None):
        self.gates: dict[str, str | None] = {}
        super().__init__(
            paths=paths,
            gate=lambda role, reason: self.gates.__setitem__(role, reason),
            finish=lambda role: None,
        )


def _tick(paths, hooks, *, games=100, ahead=1):
    cfg = scheduler.SchedulerConfig(games_per_generation=games, open_ahead=ahead)
    scheduler.tick(paths, cfg, hooks, chunk_games=_chunk_games)


def test_fills_and_completes_generation(paths):
    hooks = Hooks()
    _tick(paths, hooks)  # nothing staged: opens gen 0, stays open
    assert lifecycle.read_manifest(paths.generation_dir(0))["status"] == lifecycle.GENERATING
    assert hooks.gates["generate"] is None

    _stage(paths, "a", 60)
    _stage(paths, "b", 60)
    _tick(paths, hooks)
    gen0 = paths.generation_dir(0)
    assert lifecycle.is_complete(gen0)
    assert lifecycle.read_manifest(gen0)["committed_games"] == 120
    assert sorted(f.name for f in gen0.glob("*.slog")) == ["a.slog", "b.slog"]
    # With gen 0 complete and cursor still 0, gen 1 opens (open_ahead=1).
    assert lifecycle.read_manifest(paths.generation_dir(1))["status"] == lifecycle.GENERATING


def test_gates_when_ahead_of_trainer(paths):
    hooks = Hooks()
    _stage(paths, "a", 100)
    _stage(paths, "b", 100)
    _stage(paths, "c", 40)
    _tick(paths, hooks)
    # Gen 0 and gen 1 (cursor 0 + ahead 1) complete; gen 2 may not open.
    assert lifecycle.is_complete(paths.generation_dir(0))
    assert lifecycle.is_complete(paths.generation_dir(1))
    assert 2 not in lifecycle.list_generation_indices(paths)
    assert hooks.gates["generate"] == scheduler.GATE_REASON_AHEAD
    assert len(list(paths.staging_dir.glob("*.slog"))) == 1  # c waits in staging

    # The trainer advances; the next tick opens gen 2 and releases the gate.
    lifecycle.write_train_state(paths, {"generation_index": 1})
    _tick(paths, hooks)
    assert lifecycle.read_manifest(paths.generation_dir(2))["status"] == lifecycle.GENERATING
    assert lifecycle.read_manifest(paths.generation_dir(2))["committed_games"] == 40
    assert hooks.gates["generate"] is None


def test_ledger_deletes_resynced_duplicates(paths):
    hooks = Hooks()
    _stage(paths, "a", 100)
    _tick(paths, hooks)
    assert lifecycle.is_complete(paths.generation_dir(0))

    # The same chunk re-appears in staging (a cloud sync raced the ingest); it
    # is deleted, never assigned twice.
    _stage(paths, "a", 100)
    _tick(paths, hooks)
    assert list(paths.staging_dir.glob("*.slog")) == []
    assert lifecycle.read_manifest(paths.generation_dir(1))["committed_games"] == 0


def test_unreadable_chunk_is_quarantined(paths):
    hooks = Hooks()
    paths.staging_dir.mkdir(parents=True, exist_ok=True)
    (paths.staging_dir / "bad.slog").write_text("garbage")
    _stage(paths, "ok", 100)
    _tick(paths, hooks)
    assert lifecycle.is_complete(paths.generation_dir(0))
    assert (paths.staging_dir / "bad.bad").exists()
    assert not (paths.staging_dir / "bad.slog").exists()


def test_committed_count_self_heals(paths):
    """A chunk landing in the open generation outside the ledger/manifest path
    (a crash between rename and manifest write) is still counted."""
    hooks = Hooks()
    _tick(paths, hooks)  # opens gen 0
    gen0 = paths.generation_dir(0)
    (gen0 / "stray.slog").write_text("100")
    _tick(paths, hooks)
    assert lifecycle.is_complete(gen0)
    assert lifecycle.read_manifest(gen0)["committed_games"] == 100


def _tick_with_sidecar(paths, hooks, *, games=100):
    cfg = scheduler.SchedulerConfig(
        games_per_generation=games, open_ahead=1, chunk_sidecars=(".forgone",)
    )
    scheduler.tick(paths, cfg, hooks, chunk_games=_chunk_games)


def _stage_sidecar(paths: TagPaths, name: str, suffixes=(".forgone",)):
    paths.staging_dir.mkdir(parents=True, exist_ok=True)
    for suffix in suffixes:
        (paths.staging_dir / f"{name}{suffix}").write_text("sidecar")


def test_chunks_move_with_their_sidecars(paths):
    hooks = Hooks()
    _stage_sidecar(paths, "a")
    _stage(paths, "a", 100)
    _stage_sidecar(paths, "b")  # its .slog is still in flight
    _tick_with_sidecar(paths, hooks)
    gen0 = paths.generation_dir(0)
    assert lifecycle.is_complete(gen0)
    assert sorted(f.name for f in gen0.iterdir() if f.suffix != ".json") == [
        "a.forgone",
        "a.slog",
    ]
    assert (paths.staging_dir / "b.forgone").exists()  # waits for its .slog


def test_a_chunk_without_its_sidecar_is_quarantined(paths):
    hooks = Hooks()
    _stage(paths, "bare", 100)
    _stage_sidecar(paths, "ok")
    _stage(paths, "ok", 100)
    _tick_with_sidecar(paths, hooks)
    assert (paths.staging_dir / "bare.bad").exists()
    assert sorted(f.name for f in paths.generation_dir(0).glob("*.slog")) == ["ok.slog"]


def test_duplicates_and_quarantines_take_the_sidecar(paths):
    hooks = Hooks()
    _stage_sidecar(paths, "a")
    _stage(paths, "a", 100)
    _tick_with_sidecar(paths, hooks)
    _stage_sidecar(paths, "a")  # re-delivered
    _stage(paths, "a", 100)
    _stage_sidecar(paths, "bad")
    (paths.staging_dir / "bad.slog").write_text("garbage")
    _tick_with_sidecar(paths, hooks)
    assert sorted(f.name for f in paths.staging_dir.iterdir()) == ["bad.bad", "bad.forgone.bad"]


def test_a_chunk_with_two_sidecars_needs_both(paths):
    cfg = scheduler.SchedulerConfig(
        games_per_generation=100, open_ahead=1, chunk_sidecars=(".pool", ".group")
    )
    for name in ("whole", "half"):
        _stage(paths, name, 100)
        (paths.staging_dir / f"{name}.pool").write_text("pool")
    (paths.staging_dir / "whole.group").write_text("group")
    scheduler.tick(paths, cfg, Hooks(), chunk_games=_chunk_games)
    gen0 = paths.generation_dir(0)
    assert sorted(f.name for f in gen0.iterdir() if f.suffix != ".json") == [
        "whole.group",
        "whole.pool",
        "whole.slog",
    ]
    # The .group-less chunk is quarantined, its .pool along with it.
    assert sorted(f.name for f in paths.staging_dir.iterdir()) == ["half.bad", "half.pool.bad"]


def test_an_optional_sidecar_travels_with_its_chunk_where_there_is_one(paths):
    cfg = scheduler.SchedulerConfig(
        games_per_generation=100,
        open_ahead=1,
        chunk_sidecars=(".forgone",),
        optional_sidecars=(".prefilter",),
    )
    for name in ("recorded", "plain", "bare"):
        _stage(paths, name, 50 if name != "bare" else 100)
    _stage_sidecar(paths, "recorded", (".forgone", ".prefilter"))
    _stage_sidecar(paths, "plain")
    (paths.staging_dir / "bare.prefilter").write_text("prefilter")  # no .forgone
    scheduler.tick(paths, cfg, Hooks(), chunk_games=_chunk_games)
    gen0 = paths.generation_dir(0)
    assert sorted(f.name for f in gen0.iterdir() if f.suffix != ".json") == [
        "plain.forgone",
        "plain.slog",
        "recorded.forgone",
        "recorded.prefilter",
        "recorded.slog",
    ]
    # A chunk missing a required sidecar is quarantined with its optional one.
    assert sorted(f.name for f in paths.staging_dir.iterdir()) == ["bare.bad", "bare.prefilter.bad"]


class _FinishHooks(Hooks):
    def __init__(self, paths: TagPaths):
        super().__init__(paths=paths)
        self.finished: list[str] = []
        self.finish = self.finished.append


def _task_tick(
    tmp_path,
    *,
    max_rows: int,
    rows_trained: int | None,
    trainer_running: bool = True,
):
    """One tick_for_task on a position_eval task under tmp_path, with the
    trainer's cursor at `rows_trained` (None: no cursor yet)."""
    spec = workloads.get(POSITION_EVAL)
    paths = TagPaths("t", POSITION_EVAL, mount_root=tmp_path)
    if rows_trained is not None:
        paths.train_state_path.parent.mkdir(parents=True, exist_ok=True)
        paths.train_state_path.write_text(json.dumps({"rows_trained": rows_trained}))
    hooks = _FinishHooks(paths)
    hooks.role_running = lambda role: role == "train" and trainer_running
    task = SimpleNamespace(tag="t", params={"max_rows": max_rows})
    scheduler.tick_for_task(spec, task, hooks)
    return hooks


def _names(held: bool, n: int, every: int) -> list[str]:
    """`n` chunk names the scheduler does (or does not) hold out at `every`."""
    names = (f"c{i}" for i in range(1000))
    return [x for x in names if scheduler.is_held_out(x, every) == held][:n]


def test_held_out_chunks_fill_the_set_then_are_dropped(paths):
    every = 3
    held, kept = _names(True, 3, every), _names(False, 2, every)
    for name in held + kept:
        _stage(paths, name, 60)
        _stage_sidecar(paths, name, (".pool", ".group"))
    cfg = scheduler.SchedulerConfig(
        games_per_generation=100,
        open_ahead=1,
        chunk_sidecars=(".pool", ".group"),
        holdout_every=every,
        holdout_chunks=2,
    )
    scheduler.tick(paths, cfg, Hooks(), chunk_games=_chunk_games)
    held_dir = paths.held_out_chunks_dir
    # The first two held-out chunks, with their sidecars, make the set
    # complete; the third is ledgered and dropped.
    assert sorted(f.stem for f in held_dir.glob("*.slog")) == sorted(held[:2])
    for suffix in (".pool", ".group"):
        assert sorted(f.stem for f in held_dir.glob(f"*{suffix}")) == sorted(held[:2])
    assert lifecycle.is_complete(held_dir)
    assert lifecycle.read_manifest(held_dir)["committed_games"] == 120
    assert not list(paths.staging_dir.iterdir())
    assert set(scheduler._read_ledger(paths)) >= {f"{x}.slog" for x in held}
    # Only the rest fill generations.
    gen0 = paths.generation_dir(0)
    assert sorted(f.stem for f in gen0.glob("*.slog")) == sorted(kept)


def test_without_holdout_every_nothing_is_held_out(paths):
    for name in _names(True, 2, 3):
        _stage(paths, name, 60)
    _tick(paths, Hooks())
    assert not paths.held_out_chunks_dir.exists()
    assert len(list(paths.generation_dir(0).glob("*.slog"))) == 2


def test_finishes_the_generators_once_the_trainer_reaches_max_rows(tmp_path):
    hooks = _task_tick(tmp_path, max_rows=1000, rows_trained=1000)
    assert hooks.finished == ["generate"]
    assert "generate" not in hooks.gates  # no scheduling after the end


def test_progress_is_the_latest_generation_and_rows(paths):
    _stage(paths, "a", 100)
    _tick(paths, Hooks())  # gen 0 completes, gen 1 opens
    lifecycle.write_train_state(paths, {"rows_trained": 500})
    out = scheduler.progress(None, paths, PositionEvalParams())
    assert out == [("generation", 0), ("rows", 500)]


@pytest.mark.parametrize(("rows_trained", "expected"), [(None, False), (999, False), (1000, True)])
def test_complete_once_the_trainer_reaches_max_rows(paths, rows_trained, expected):
    if rows_trained is not None:
        lifecycle.write_train_state(paths, {"rows_trained": rows_trained})
    assert scheduler.complete(None, paths, PositionEvalParams(max_rows=1000)) is expected


# ---- the controller only gates: the data home schedules ----------------------


def _write_state(paths: TagPaths, gate: str | None, heartbeat: float):
    paths.root.mkdir(parents=True, exist_ok=True)
    (paths.root / SCHEDULER_STATE_REL).write_text(
        json.dumps({"gate": gate, "heartbeat": heartbeat})
    )


@pytest.mark.parametrize(("max_rows", "rows_trained"), [(1000, 999), (1000, None), (0, 10**9)])
def test_the_tag_is_gated_from_its_record_and_never_ticked(tmp_path, max_rows, rows_trained):
    """Short of max_rows (or without one), the data home runs the scheduler;
    the controller must not touch the tree (a second scheduler), only carry
    the home's gate to the generators."""
    paths = TagPaths("t", POSITION_EVAL, mount_root=tmp_path)
    _write_state(paths, scheduler.GATE_REASON_AHEAD, time.time())
    hooks = _task_tick(tmp_path, max_rows=max_rows, rows_trained=rows_trained)
    assert hooks.finished == []
    assert hooks.gates["generate"] == scheduler.GATE_REASON_AHEAD
    assert lifecycle.list_generation_indices(paths) == []  # no generation opened here


@pytest.mark.parametrize(
    ("trainer_running", "record_age", "expected"),
    [
        (True, 1.0, None),  # fresh and ungated: generate
        (False, 1.0, scheduler.GATE_REASON_NO_TRAINER),  # nothing would take the chunks
        (True, scheduler.HEARTBEAT_STALE_SECONDS + 1, scheduler.GATE_REASON_NO_HEARTBEAT),
        (True, None, scheduler.GATE_REASON_NO_HEARTBEAT),  # no record yet (trainer starting)
    ],
)
def test_home_gate(paths, trainer_running, record_age, expected):
    """`record_age`: how long ago this controller saw the heartbeat change."""
    start = 1_000_000.0
    if record_age is not None:
        _write_state(paths, None, 12345.0)  # the home's clock: irrelevant
        scheduler.home_gate(paths, True, start)  # first seen now
    assert scheduler.home_gate(paths, trainer_running, start + (record_age or 0)) == expected


def test_the_heartbeat_is_judged_on_the_controllers_clock(paths):
    """A home whose clock is far off (or simply another machine's) neither
    parks its generators nor hides a dead heartbeat: what counts is when the
    controller saw the value change."""
    t = 2_000_000.0
    _write_state(paths, None, 1.0)  # a heartbeat from 1970, by the home's clock
    assert scheduler.home_gate(paths, True, t) is None
    later = t + scheduler.HEARTBEAT_STALE_SECONDS + 1
    assert scheduler.home_gate(paths, True, later) == scheduler.GATE_REASON_NO_HEARTBEAT
    _write_state(paths, None, 2.0)  # it beat again
    assert scheduler.home_gate(paths, True, later) is None
