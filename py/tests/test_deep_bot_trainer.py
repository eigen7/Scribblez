"""The deep_bot trainer (scribblez/deep_bot/trainer.py):
release 0 from the seeds, a generation scored under the newest release and
release 0, trained and published as the next release, and the checkpoint
that both resumes the tag and seeds the next generation's tag."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

_ENGINE_DIR = Path(__file__).resolve().parents[2] / "target" / "engine"
LEAVES = Path("/workspace/mount/macondo/data/strategy/NWL23/leaves.klv2")

if not (_ENGINE_DIR / "libscribblez_ffi.so").is_file():
    pytest.skip("libscribblez_ffi.so not built -- run py/build.py first", allow_module_level=True)
if not LEAVES.exists():
    pytest.skip("HastyBot leave values not installed", allow_module_level=True)

from cloud.sinks import LocalSink  # noqa: E402
from scribblez import workloads  # noqa: E402
from scribblez.deep_bot import (  # noqa: E402
    ACTION,
    DRAW,
    KINDS,
    LAYOUT,
    RACK,
    SEEDED,
    VALUE,
    prefilter,
    release,
    seeds,
    trainer,
    unit_set,
    units,
)
from scribblez.ffi import format_layout  # noqa: E402
from scribblez.generational import lifecycle  # noqa: E402
from scribblez.generational.records import TrainRecorder  # noqa: E402
from scribblez.paths import TagPaths  # noqa: E402
from scribblez.position_eval.trainer import OutputDeliverer  # noqa: E402
from scribblez.rack_inference import forgone  # noqa: E402
from scribblez.selfplay import run_games  # noqa: E402
from scribblez.workloads import deep_bot  # noqa: E402
from scribblez.workloads.deep_bot import DeepBotParams  # noqa: E402
from scribblez.workloads.rack_inference import RackInferenceParams  # noqa: E402
from scribblez.workloads.value_net import ValueNetParams  # noqa: E402

CPU = torch.device("cpu")
SPEC = workloads.get("deep_bot")
# The smallest seeds, and a tag whose generation is the tests' one game.
SEED_PARAMS = {
    RACK: RackInferenceParams(trunk_channels=8, num_blocks=1, batch_size=2),
    VALUE: ValueNetParams(trunk="conv", width=8, depth=1, batch_size=2),
}
# The value network in known mode: the chunk has no .belief sidecars, which need a GPU
# to serve the rack inference model (test_value_net_rows.py covers the
# belief-mode rows).
PARAMS = DeepBotParams(
    games_per_generation=1,
    rack_window=1,
    value_window=1,
    draw_window=1,
    action_window=1,
    value_belief_fraction=0.0,
)


@pytest.fixture(scope="module")
def chunk(tmp_path_factory) -> Path:
    """A one-game chunk of HastyBot self-play with its forgone plays: the
    trainer reads any policy's games alike."""
    made = tmp_path_factory.mktemp("chunk") / "chunk"
    assert run_games(made, num_games=1, threads=2, player_spec="--type=hastybot-endgame") == 0
    forgone.write_sidecars(made, threads=2)
    return made


def save_tiny_seed(paths: TagPaths, kind: str):
    """Save a tiny standalone seed of `kind` where the tag keeps its seeds."""
    unit = units.UNIT_CLASSES[kind](SEED_PARAMS[kind], CPU)
    config = asdict(SEED_PARAMS[kind]) | unit.versions()
    path = seeds.seed_path(paths, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": unit.model.state_dict(), "config": config}, path)


def _generation_0(paths: TagPaths, chunk: Path):
    gen_dir = lifecycle.open_generation(paths, 0, target_games=1)
    for f in chunk.iterdir():
        shutil.copy(f, gen_dir / f.name)
    lifecycle.mark_complete(gen_dir, 1)


@pytest.fixture
def tag(chunk, tmp_path, monkeypatch) -> TagPaths:
    """A tag with its two seeds and the chunk as its complete generation 0."""
    # Compiling the tiny models would take most of the suite's time.
    monkeypatch.setattr(torch, "compile", lambda model: model)
    paths = SPEC.paths("g1", tmp_path)
    torch.manual_seed(0)
    for kind in SEEDED:
        save_tiny_seed(paths, kind)
    _generation_0(paths, chunk)
    return paths


def _context(paths: TagPaths, monkeypatch, remote: bool = False):
    recorder = TrainRecorder(LocalSink(paths.root))
    staged = []
    monkeypatch.setattr(recorder, "deliver_staged", staged.append)
    ctx = {
        "tag": paths.tag,
        "sink": LocalSink(paths.root),
        "remote": remote,
        "cpu": type("Cpu", (), {"dataloader_workers": 1})(),
        "stats": type("S", (), {"cycle_done": lambda self, phases, units, nbytes: None})(),
        "deliverer": OutputDeliverer(),
    }
    return recorder, ctx, staged


def _equal_weights(a, b) -> bool:
    sb = b.state_dict()
    return all(torch.equal(v, sb[k]) for k, v in a.state_dict().items())


def test_a_generation_is_scored_trained_and_published_and_seeds_the_next_tag(
    tag, chunk, monkeypatch
):
    """The trainer's one end-to-end case, a few seconds: two sets of units
    built, a generation scored twice and trained, two releases exported, and
    a next tag built from the checkpoint."""
    by_kind = units.build_units(tag, PARAMS, CPU, KINDS)
    baseline = units.build_units(tag, PARAMS, CPU, KINDS)
    recorder, ctx, staged = _context(tag, monkeypatch)
    state = trainer.DeepBotState()
    trainer.ensure_newest_release(by_kind, tag, "g1", False, state)
    assert release.newest(tag) == 0
    assert all((tag.root / rel).is_file() for rel in LAYOUT.files(tag, 0))
    # The draw and action-value networks start from the value network's trunk.
    assert _equal_weights(by_kind[DRAW].model.trunk, by_kind[VALUE].model.trunk)
    assert _equal_weights(by_kind[ACTION].model.trunk, by_kind[VALUE].model.trunk)
    for unit in by_kind.values():
        unit.start(recorder, 0)

    trainer.run_one_generation(by_kind, baseline, recorder, tag, PARAMS, state, ctx)
    ctx["deliverer"].drain()

    assert (state.generation_index, state.rows_trained) == (1, 1)
    assert state.rack_rows > 0 and state.value_rows > 0 and state.draw_rows > 0
    # HastyBot's games label no turns: the action-value network trains nothing.
    assert state.action_rows == 0
    names = sorted(p.name for p in release.release_dir(tag, 1).iterdir())
    assert names == ["action.onnx", "draw.onnx", "manifest.json", "rack.onnx", "value.onnx"]
    assert release.read_manifest(tag, 1)["rows_trained"] == {
        RACK: state.rack_rows,
        VALUE: state.value_rows,
        DRAW: state.draw_rows,
        ACTION: 0,
    }
    (record,) = [s.record["metrics"] for s in staged]
    for key in (
        "rack_eval_nll_vs_uniform",
        "value_eval_model_logloss",
        "value_activation_peak",
        "draw_eval_logloss",
    ):
        # Before any training the newest release is release 0.
        assert record[key] == record[f"r0_{key}"], key
    # A new draw network rates as the baseline does.
    assert record["draw_eval_rows"] > 0
    assert record["r0_draw_eval_logloss"] == pytest.approx(record["draw_eval_logloss_baseline"])
    assert record["loss_rack"] > 0 and record["loss_value"] > 0 and record["loss_draw"] > 0
    assert record["loss_action"] == 0 and "action_eval_positions" not in record
    # HastyBot's games make no prefilter records: an empty summary.
    assert record["prefilter_turns"] == 0
    summary = json.loads((tag.root / prefilter.summary_rel(0)).read_text())
    assert summary["turns"] == 0

    resumed = units.build_units(tag, PARAMS, CPU, KINDS)
    assert unit_set.resume(resumed, tag, CPU, trainer.DeepBotState) == state
    assert all(_equal_weights(resumed[k].model, by_kind[k].model) for k in KINDS)
    assert not _equal_weights(baseline[RACK].model, by_kind[RACK].model)

    # The next generation's tag starts from this one's trained models, with
    # this tag's architecture and its own clocks.
    following = SPEC.paths("g2", tag.mount_root)
    params = DeepBotParams(seed_tag="g1", rack_window=3)
    deep_bot.finalize(SPEC, following, params)
    seeded = units.build_units(following, params, CPU, KINDS)
    assert all(_equal_weights(seeded[k].model, by_kind[k].model) for k in KINDS)
    assert seeded[VALUE].params.width == SEED_PARAMS[VALUE].width
    assert seeded[RACK].params.window == 3


def test_a_remote_trainers_release_reaches_the_controller(tag, monkeypatch):
    by_kind = units.build_units(tag, PARAMS, CPU, KINDS)
    trainer.ensure_newest_release(by_kind, tag, "g1", True, trainer.DeepBotState())

    home = TagPaths("g1", SPEC.name, tag.mount_root / "controller")
    pulled = home.root / release.OUTBOX
    shutil.move(tag.root / release.OUTBOX, pulled)
    release.install(pulled / "release_000000", home)

    assert release.newest(home) == 0
    assert [(home.root / rel).is_file() for rel in LAYOUT.files(home, 0)] == [True] * 5


def test_a_checkpoint_without_the_value_networks_offspring_resumes_them_at_its_seed(tag):
    """A tag checkpointed before the workload had a draw network or an
    action-value network resumes its other models and starts those two from
    the value network's seed."""
    by_kind = units.build_units(tag, PARAMS, CPU, KINDS)
    older = {kind: by_kind[kind] for kind in SEEDED}
    with torch.no_grad():
        for unit in older.values():
            for p in unit.model.parameters():
                p.add_(1.0)
    state = trainer.DeepBotState(generation_index=3, rack_rows=7, value_rows=7)
    unit_set.save(tag, older, PARAMS, state)

    resumed = units.build_units(tag, PARAMS, CPU, KINDS)
    assert unit_set.resume(resumed, tag, CPU, trainer.DeepBotState) == state
    assert all(_equal_weights(resumed[k].model, by_kind[k].model) for k in SEEDED)
    seed = units.build_units(tag, PARAMS, CPU, (VALUE,))[VALUE]
    draw = resumed[DRAW].model
    assert _equal_weights(draw.trunk, seed.model.trunk)
    assert not any(p.any() for p in draw.head[-1].parameters())  # rates as the baseline
    assert resumed[DRAW].params.window == PARAMS.draw_window
    assert _equal_weights(resumed[ACTION].model.trunk, seed.model.trunk)
    assert resumed[ACTION].params.window == PARAMS.action_window
    assert resumed[ACTION].params.head_layers == PARAMS.action_head_layers
    factored = units.build_units(tag, replace(PARAMS, action_head_layers=0), CPU, (ACTION,))
    assert len(factored[ACTION].model.layers) == 0


def test_self_play_rates_luck_against_the_draw_networks_samples():
    assert deep_bot.DRAW_SAMPLES == format_layout()["constants"]["draw_value"]["ratings"] - 1


def test_the_value_network_trains_the_tags_share_of_belief_mode_rows_and_its_luck():
    seed = asdict(SEED_PARAMS[VALUE])
    params = replace(
        PARAMS,
        value_belief_fraction=0.25,
        value_wld_loss="expected_score_mse",
        value_luck_weight=0.5,
        value_luck_source="network",
    )
    value = units.unit_params(VALUE, seed, params)
    assert (value.belief_fraction, value.wld_loss, value.luck_weight, value.luck_source) == (
        0.25,
        "expected_score_mse",
        0.5,
        "network",
    )


def test_a_generation_is_scored_on_a_seeded_sample_of_whole_chunks(chunk, tmp_path):
    slog = next(chunk.glob("*.slog"))
    for i in range(6):
        shutil.copy(slog, tmp_path / f"c{i}.slog")
    sample = trainer.scoring_sample(tmp_path, games=2, generation=3)
    assert len(sample) == 2  # one game each
    assert sample == trainer.scoring_sample(tmp_path, games=2, generation=3)
    assert {tuple(trainer.scoring_sample(tmp_path, 2, g)) for g in range(8)} != {tuple(sample)}
    assert trainer.scoring_sample(tmp_path, games=0, generation=3) == sorted(
        tmp_path.glob("*.slog")
    )
