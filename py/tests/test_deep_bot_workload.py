"""The deep_bot workload (scribblez/workloads/deep_bot.py)
and its measure role: seeds copied at creation, generators on release 0, and
the matches spread over several measure slots (deep_bot/
measure_dispatch.py) and played by each (measure.py)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from cloud.sinks import LocalSink
from scribblez import workloads
from scribblez.dashboard import api, db, plots, value_net_api
from scribblez.dashboard.slot_files import LocalSlotFiles
from scribblez.deep_bot import (
    DRAW,
    LAYOUT,
    RACK,
    SEEDED,
    VALUE,
    known_positions,
    matches,
    measure,
    measure_dispatch,
    prefilter,
    release,
    seeds,
)
from scribblez.generational import lifecycle
from scribblez.match_eval import harness
from scribblez.params import ParamsError
from scribblez.paths import DONE_SUFFIX, TagPaths
from scribblez.rack_inference import forgone
from scribblez.value_net import beliefs
from scribblez.value_net import positions as value_positions
from scribblez.workloads import deep_bot, selfplay_gen
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.deep_bot import DeepBotParams

SPEC = workloads.get("deep_bot")
PARAMS = DeepBotParams(
    seed_rack_tag="i", seed_value_tag="l", match_games=4, match_seed=7, match_every_generations=2
)


def _checkpoint(paths: TagPaths, text: str) -> Path:
    """A stand-in rolling checkpoint of the tag at `paths`."""
    paths.rolling_checkpoint.parent.mkdir(parents=True)
    paths.rolling_checkpoint.write_text(text)
    return paths.rolling_checkpoint


def _publish(paths: TagPaths, number: int, kinds: tuple[str, ...] = LAYOUT.kinds):
    """Release `number` of the models `kinds`, each export holding its
    release's number."""
    release.release_dir(paths, number).mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        release.export_path(paths, number, kind).write_text(f"{number}")
    replace(LAYOUT, kinds=kinds).write_manifest(paths, number, paths.tag, {})


def test_a_tag_takes_one_kind_of_seed():
    with pytest.raises(ParamsError, match="not both"):
        DeepBotParams(seed_tag="g1", seed_value_tag="l")
    with pytest.raises(ParamsError, match="even"):
        replace(PARAMS, match_games=3)
    assert replace(PARAMS, rack_window=2, value_window=5).window == 5
    assert replace(PARAMS, draw_window=6).window == 6


def test_creating_a_tag_copies_the_standalone_seeds(tmp_path):
    for kind in SEEDED:
        tag = getattr(PARAMS, f"seed_{kind}_tag")
        _checkpoint(TagPaths(tag, seeds.WORKLOADS[kind], tmp_path), kind)
    paths = SPEC.paths("t", tmp_path)

    assert deep_bot.finalize(SPEC, paths, PARAMS) == PARAMS

    for kind in SEEDED:
        assert seeds.seed_path(paths, kind).read_text() == kind
    assert SPEC.role("train").tag_files
    assert workloads.resolve(SPEC.role("train").tag_files)(paths, PARAMS) == [
        "seeds/rack.pt",
        "seeds/value.pt",
    ]


def test_a_tag_seeded_from_the_previous_generation_copies_its_checkpoint_for_both(tmp_path):
    _checkpoint(SPEC.paths("g1", tmp_path), "generation 1")
    paths = SPEC.paths("g2", tmp_path)
    params = DeepBotParams(seed_tag="g1")

    deep_bot.finalize(SPEC, paths, params)

    assert [seeds.seed_path(paths, kind).read_text() for kind in SEEDED] == ["generation 1"] * 2


def test_a_missing_seed_refuses_the_tag_before_anything_is_copied(tmp_path):
    _checkpoint(TagPaths("i", seeds.WORKLOADS[RACK], tmp_path), RACK)
    paths = SPEC.paths("t", tmp_path)
    with pytest.raises(ParamsError, match="value_net tag 'l' has no checkpoint"):
        deep_bot.finalize(SPEC, paths, PARAMS)
    with pytest.raises(ParamsError, match="deep_bot tag 'g0' has no checkpoint"):
        deep_bot.finalize(SPEC, paths, DeepBotParams(seed_tag="g0"))
    assert not seeds.seed_path(paths, RACK).exists()


def _ctx(tmp_path, role: str, max_cycles: int = 1, worker_id: str = "local-0") -> WorkerContext:
    return WorkerContext(
        spec=SPEC,
        role=SPEC.role(role),
        tag="t",
        params=PARAMS,
        worker_id=worker_id,
        threads=2,
        max_cycles=max_cycles,
        sink=LocalSink(SPEC.data_dir("t", tmp_path)),
        mount_root=tmp_path,
    )


def test_each_cycle_plays_the_newest_release_with_its_sidecars(tmp_path, monkeypatch):
    paths = SPEC.paths("t", tmp_path)
    _publish(paths, 0)
    played, sidecar_models, openings = [], [], []

    def run_games(out_dir, player_spec, **kwargs):
        played.append(player_spec)
        openings.append(
            (kwargs["random_opening_mean"], kwargs["luck_samples"], kwargs["luck_model"])
        )
        (out_dir / f"{out_dir.name}.slog").write_bytes(b"x")
        if len(played) == 1:
            # Only the first chunk's games made prefilter records and their
            # labels, one a miss, which the .slog writer wrote again under
            # prefilter_misses/.
            for suffix in (".prefilter", ".actionvalues"):
                (out_dir / f"{out_dir.name}{suffix}").write_bytes(b"x")
            misses = out_dir / prefilter.MISSES_DIR
            misses.mkdir()
            for suffix in (".slog", ".prefilter", ".actionvalues"):
                (misses / f"{out_dir.name}{suffix}").write_bytes(b"x")
            _publish(paths, 1)  # the trainer publishes while the first chunk plays
        return 0

    def write_suffix(suffix, chunk_dir):
        for slog in chunk_dir.glob("*.slog"):
            slog.with_suffix(suffix).write_bytes(b"x")

    def write_beliefs(chunk_dir, leave, threads):
        sidecar_models.append(leave)
        write_suffix(beliefs.SUFFIX, chunk_dir)

    monkeypatch.setattr(selfplay_gen, "run_games", run_games)

    def write_forgone(chunk_dir, threads):
        write_suffix(forgone.SUFFIX, chunk_dir)

    monkeypatch.setattr(forgone, "write_sidecars", write_forgone)
    monkeypatch.setattr(beliefs, "write_sidecars", write_beliefs)

    assert deep_bot.run_generate(_ctx(tmp_path, "generate", max_cycles=2)) == 0

    def spec(number):
        leaf, leave = (release.export_path(paths, number, kind) for kind in (VALUE, RACK))
        return (
            f"--type=deepbot-endgame --value-model={leaf} --rack-inference={leave} "
            "--candidates=50 --opp-leaves=16 --explore-moves=5 --explore-temperature=0.02 "
            "--belief-mode --prefilter-probability=0.048 --prefilter-keep-k=50"
        )

    assert played == [spec(0), spec(1)]
    # Self-play opens each game with DeepBot's exploratory plies and rates its
    # refills' luck by the release's draw network too.
    assert openings == [
        (PARAMS.explore_plies_mean, PARAMS.luck_samples, release.export_path(paths, n, DRAW))
        for n in (0, 1)
    ]
    # The first chunk's misses get their sidecars under the same release.
    leaves = [release.export_path(paths, n, RACK) for n in (0, 1)]
    assert sidecar_models == [leaves[0], leaves[0], leaves[1]]
    staged = sorted(p.suffix for p in (paths.data_dir / "staging").iterdir())
    assert staged == [
        ".actionvalues",
        ".belief",
        ".belief",
        ".forgone",
        ".forgone",
        ".prefilter",
        ".slog",
        ".slog",
    ]
    # The misses go beside the generations, not to staging.
    kept = sorted(p.suffix for p in (paths.data_dir / prefilter.MISSES_DIR).iterdir())
    assert kept == [".actionvalues", ".belief", ".forgone", ".prefilter", ".slog"]
    tag_files = workloads.resolve(SPEC.role("generate").tag_files)
    assert tag_files(paths, PARAMS) == [
        "releases/release_000001/rack.onnx",
        "releases/release_000001/value.onnx",
        "releases/release_000001/draw.onnx",
        "releases/release_000001/action.onnx",
        "releases/release_000001/manifest.json",
    ]


def test_a_release_without_a_draw_network_rates_luck_by_the_baseline(tmp_path):
    """A release published before the workload had a draw network holds the
    two other models, which is all its files and its generators take."""
    paths = SPEC.paths("t", tmp_path)
    _publish(paths, 0, kinds=(RACK, VALUE))
    _publish(paths, 1)
    assert LAYOUT.files(paths, 0) == [
        "releases/release_000000/rack.onnx",
        "releases/release_000000/value.onnx",
        "releases/release_000000/manifest.json",
    ]
    assert deep_bot.luck_model(paths, 0, PARAMS) is None
    assert deep_bot.luck_model(paths, 1, PARAMS) == release.export_path(paths, 1, DRAW)
    assert deep_bot.luck_model(paths, 1, replace(PARAMS, luck_samples=0)) is None


def test_a_generator_without_a_release_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="no release under"):
        deep_bot.run_generate(_ctx(tmp_path, "generate"))
    assert workloads.resolve(SPEC.role("generate").tag_files)(SPEC.paths("t", tmp_path), None) == []


def test_the_policy_params_name_deepbots_options(tmp_path):
    known = replace(PARAMS, candidates=10, belief_mode=False, opp_leaves=8)
    spec = deep_bot.deepbot_spec(Path("value.onnx"), Path("rack.onnx"), known)
    assert spec.endswith(
        "--candidates=10 --opp-leaves=8 --explore-moves=5 --explore-temperature=0.02"
    )
    greedy = deep_bot.deepbot_spec(Path("value.onnx"), Path("rack.onnx"), PARAMS)
    assert greedy.endswith("--belief-mode")
    with pytest.raises(ParamsError, match="games_per_chunk"):
        replace(PARAMS, games_per_chunk=0)
    with pytest.raises(ParamsError, match="explore_temperature"):
        replace(PARAMS, explore_temperature=0.0)
    with pytest.raises(ParamsError, match="value_luck_weight needs"):
        replace(PARAMS, value_luck_weight=1.0)
    with pytest.raises(ParamsError, match="value_luck_weight needs"):
        replace(PARAMS, value_luck_weight=1.0, value_wld_loss="expected_score_mse", luck_samples=0)
    with pytest.raises(ParamsError, match="luck_samples must be 0 or 64"):
        replace(PARAMS, luck_samples=32)
    with pytest.raises(ParamsError, match="search_first_deals"):
        replace(PARAMS, search_first_deals=0)


def test_progress_names_the_newest_release_and_complete_reads_the_cursor(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    assert deep_bot.progress(SPEC, paths, PARAMS) == []
    _publish(paths, 0)
    _publish(paths, 1)
    lifecycle.write_train_state(paths, {"generation_index": 1, "rows_trained": 42})
    assert deep_bot.progress(SPEC, paths, PARAMS) == [("release", 1), ("games trained on", 42)]
    assert not deep_bot.complete(SPEC, paths, replace(PARAMS, max_generations=2))
    assert deep_bot.complete(SPEC, paths, replace(PARAMS, max_generations=1))


@pytest.fixture
def paths(tmp_path):
    paths = SPEC.paths("t", tmp_path)
    paths.root.mkdir(parents=True)
    db.connect(paths.dashboard_db).close()
    return paths


def _slots(paths, n: int) -> list[LocalSlotFiles]:
    return [LocalSlotFiles(f"local-{i}", paths.root) for i in range(n)]


def _assigned(paths, slot) -> list[str]:
    folder = paths.match_inbox_dir(slot.worker_id) / measure.ASSIGNED_DIR
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def _tick(paths, slots, params=PARAMS) -> bool:
    return measure_dispatch.tick(SPEC, paths, params, slots)


def _games(wins: int, pairs: int = 2, seed: int = 7) -> list[dict]:
    """play_game's result lines for `pairs` mirrored pairs in which player 0
    wins the first `wins` games and loses the rest."""
    lines = []
    for g in range(2 * pairs):
        seats = [0, 1] if g % 2 == 0 else [1, 0]
        own, opp = (400, 300) if g < wins else (300, 400)
        scores = [own, opp] if seats[0] == 0 else [opp, own]
        lines.append({"seed": seed + g // 2, "seat_players": seats, "seat_scores": scores})
    return lines


def _finish(paths, slot, wins: int = 3):
    """What a slot's worker does with its assignment: deliver the match's
    rows and mark the assignment played."""
    inbox = paths.match_inbox_dir(slot.worker_id)
    number, opponent = measure.assigned_match(inbox)
    record = matches.result_record(number, opponent, _games(wins), 1.0)
    path = paths.data_dir / matches.result_rel(number, opponent)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    token = inbox / measure.ASSIGNED_DIR / measure.token_name(number, opponent)
    token.rename(token.with_name(token.name + DONE_SUFFIX))


def test_the_due_matches_go_to_different_slots_newest_release_first(paths):
    for number in range(5):
        _publish(paths, number)
    slots = _slots(paths, 4)

    assert _tick(paths, slots)

    # Releases 4, 2 and 0 are due (every 2nd); release 0 plays HastyBot only.
    assert [_assigned(paths, s) for s in slots] == [
        ["release_000004-hastybot.json"],
        ["release_000004-release_0.json"],
        ["release_000002-hastybot.json"],
        ["release_000002-release_0.json"],
    ]
    inbox = paths.match_inbox_dir("local-1")
    for number in (0, 4):
        exports = LAYOUT.files(paths, number)[:-1]
        assert all((inbox / rel).read_text() == f"{number}" for rel in exports)
    assert measure.assigned_match(inbox) == (4, "release_0")

    # Every slot is busy until its result is recorded.
    _tick(paths, slots)
    assert sum(len(_assigned(paths, s)) for s in slots) == 4


def test_a_recorded_match_frees_its_slot_for_the_next_one(paths):
    for number in range(3):
        _publish(paths, number)
    slots = _slots(paths, 1)
    _tick(paths, slots)
    _finish(paths, slots[0])

    assert _tick(paths, slots)

    conn = db.connect(paths.dashboard_db)
    rows = db.read_release_matches(conn)
    conn.close()
    assert [(r["release"], r["opponent"], r["score"]) for r in rows] == [(2, "hastybot", 0.75)]
    assert _assigned(paths, slots[0]) == ["release_000002-release_0.json"]
    # Release 0 stays in the inbox; it is every assignment's opponent.
    assert (paths.match_inbox_dir("local-0") / LAYOUT.files(paths, 0)[-1]).is_file()


def test_nothing_is_owed_once_every_due_release_is_measured(paths):
    for number in range(3):
        _publish(paths, number)
    slots = _slots(paths, 2)
    params = replace(PARAMS, match_every_generations=2)
    for _ in range(2):  # three matches over two slots
        _tick(paths, slots, params)
        for slot in slots:
            if any(not n.endswith(DONE_SUFFIX) for n in _assigned(paths, slot)):
                _finish(paths, slot)
    lifecycle.write_train_state(paths, {"generation_index": 3})
    assert _tick(paths, slots, params)  # release 3 is still on its way from the trainer
    lifecycle.write_train_state(paths, {"generation_index": 2})

    assert not _tick(paths, slots, params)

    # Spent assignments and their release are cleared lazily, at the next
    # assignment; nothing new is assigned.
    assert all(n.endswith(DONE_SUFFIX) for s in slots for n in _assigned(paths, s))


def test_a_quarantined_result_falls_due_again(paths):
    _publish(paths, 0)
    slots = _slots(paths, 1)
    _tick(paths, slots)
    inbox = paths.match_inbox_dir("local-0")
    path = paths.data_dir / matches.result_rel(0, matches.HASTYBOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json")
    token = inbox / measure.ASSIGNED_DIR / measure.token_name(0, matches.HASTYBOT)
    token.rename(token.with_name(token.name + DONE_SUFFIX))

    assert _tick(paths, slots)

    assert path.with_suffix(".bad").exists()
    assert _assigned(paths, slots[0]) == ["release_000000-hastybot.json"]


def test_the_worker_plays_its_match_and_analyzes_with_hastybots(paths, tmp_path, monkeypatch):
    _publish(paths, 0)
    _publish(paths, 2)
    slot = _slots(paths, 1)[0]
    _tick(paths, [slot])
    played = []

    def play_round(player0, player1, num_pairs, threads, seed, results_file, slog_dir):
        played.append((player0, player1, num_pairs, seed, slog_dir))
        results_file.write_text("\n".join(json.dumps(g) for g in _games(wins=3)))

    analyzed = []

    def ask(positions, player, work, threads):
        analyzed.append(player)
        return [{"pick": "", "values": []} for _ in positions]

    searched = []

    def search(positions, leaf, leave, options, work, threads):
        searched.append((leaf, leave, options))
        return [{"candidates": [{"move": "8H AB", "deals": [0.5, 0.7]}]} for _ in positions]

    monkeypatch.setattr(harness, "play_round", play_round)
    monkeypatch.setattr(known_positions, "ask", ask)
    monkeypatch.setattr(known_positions, "search", search)
    ctx = _ctx(tmp_path, "measure", max_cycles=1)

    assert measure.run(ctx) == 0

    inbox = paths.match_inbox_dir("local-0")
    (player0, player1, pairs, seed, slog_dir) = played[0]
    assert f"--value-model={inbox / release.export_rel(2, VALUE)}" in player0
    assert (
        "--candidates=50 --opp-leaves=16 --explore-moves=5 --explore-temperature=0.02 --belief-mode"
        in player0
    )
    assert player1 == matches.HASTYBOT_SPEC
    assert (pairs, seed, slog_dir) == (2, 7, None)  # the games are not kept
    (spec,) = analyzed
    assert f"--rack-inference={inbox / release.export_rel(2, RACK)}" in spec
    assert "--opp-leaves=128" in spec
    analysis = json.loads((paths.data_dir / value_positions.rel(2)).read_text())
    assert analysis["generation"] == 2
    # The search at each position, under the release's own models, with the
    # self-play's settings and the analysis's deals.
    ((leaf, leave, options),) = searched
    assert leaf == inbox / release.export_rel(2, VALUE)
    assert leave == inbox / release.export_rel(2, RACK)
    assert "--search-deals=64" in options and "--search-candidates=50" in options
    assert analysis["search"]["deals"] == 64
    assert all(e["search"] == {"8H AB": pytest.approx(0.6)} for e in analysis["positions"].values())
    assert measure.assigned_match(inbox) is None  # marked played

    _tick(paths, [slot])
    # The Positions tab's slider reads the release's match against HastyBot.
    (entry,) = value_net_api.generation_list(paths)
    assert (entry["generation"], entry["rows_trained"], entry["score"]) == (2, None, 0.75)
    assert _assigned(paths, slot) == ["release_000002-release_0.json"]


def test_the_match_against_release_0_plays_its_leafbot(paths, tmp_path, monkeypatch):
    _publish(paths, 0)
    _publish(paths, 2)
    slots = _slots(paths, 2)
    _tick(paths, slots)
    played = []

    def play_round(player0, player1, num_pairs, threads, seed, results_file, slog_dir):
        played.append(player1)
        results_file.write_text("\n".join(json.dumps(g) for g in _games(wins=1)))

    monkeypatch.setattr(harness, "play_round", play_round)

    assert measure.run(_ctx(tmp_path, "measure", worker_id="local-1")) == 0

    inbox = paths.match_inbox_dir("local-1")
    assert played == [
        f"--type=deepbot-endgame --value-model={inbox / release.export_rel(0, VALUE)} "
        f"--rack-inference={inbox / release.export_rel(0, RACK)} "
        "--candidates=50 --opp-leaves=16 --explore-moves=5 --explore-temperature=0.02 "
        "--belief-mode"
    ]
    assert not (paths.data_dir / value_positions.rel(2)).exists()  # analyzed with HastyBot's


def test_the_training_tab_draws_each_model_beside_release_0(paths):
    keys = {k for group in plots.DEEP_BOT_QUALITY for k in group[1]}
    assert {"rack_eval_nll_vs_uniform", "r0_value_eval_wld_nll", "loss_value"} <= keys
    conn = db.connect(paths.dashboard_db)
    assert api.FIGURES["deep_bot_metrics"](conn, {}, str(paths.mount_root)) is None
    db.write_metrics(conn, 0, {"positions": 1, **dict.fromkeys(keys, 0.5)})
    assert api.FIGURES["deep_bot_metrics"](conn, {}, str(paths.mount_root)) is not None
    conn.close()
