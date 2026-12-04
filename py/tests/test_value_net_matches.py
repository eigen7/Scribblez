"""value_net's match_eval role: the rack inference model the matches
draw opponent leaves from is pinned at task creation and staged for a remote
slot, and each assigned export plays as DeepBot under hidden leaves."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from cloud.sinks import LocalSink
from scribblez import params
from scribblez.deep_bot import known_positions
from scribblez.match_eval import runner
from scribblez.match_eval.harness import RoundResult
from scribblez.paths import TagPaths
from scribblez.trunk_arms import TRUNK_CONV, TRUNK_TRANSFORMER
from scribblez.value_net import positions as value_positions
from scribblez.workloads import value_net
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.known_position_inputs import INPUT_DIR as POSITIONS_INPUT_DIR
from scribblez.workloads.value_net import (
    RACK_INFERENCE,
    RACK_INPUT,
    SPEC,
    ValueNetParams,
)

RACK_TAG = "li"
PARAMS = ValueNetParams(rack_inference_tag=RACK_TAG)


def _leave_exports(mount: Path, gens: list[int]) -> TagPaths:
    paths = TagPaths(RACK_TAG, RACK_INFERENCE, mount)
    paths.onnx_dir.mkdir(parents=True, exist_ok=True)
    for g in gens:
        paths.onnx_path(g).write_bytes(b"onnx")
    return paths


def _value_tag(mount: Path) -> TagPaths:
    return TagPaths("leaf", "value_net", mount)


def test_the_rack_model_pins_its_latest_export(tmp_path):
    _leave_exports(tmp_path, [3, 5])
    pinned = value_net.finalize(SPEC, _value_tag(tmp_path), PARAMS)
    assert pinned.rack_inference_generation == 5


@pytest.mark.parametrize(
    "changes",
    [
        {"rack_inference_tag": ""},
        {"rack_inference_generation": 4},  # no export
        {"rack_inference_tag": "missing"},
    ],
)
def test_a_tag_without_a_usable_rack_model_is_refused_at_task_creation(tmp_path, changes):
    _leave_exports(tmp_path, [3, 5])
    with pytest.raises(params.ParamsError):
        value_net.finalize(SPEC, _value_tag(tmp_path), replace(PARAMS, **changes))


def test_the_rack_model_is_pinned_without_matches_too(tmp_path):
    """The trainer's .belief sidecars are under it."""
    _leave_exports(tmp_path, [3, 5])
    off = replace(PARAMS, match_every_generations=0)
    assert value_net.finalize(SPEC, _value_tag(tmp_path), off).rack_inference_generation == 5


def test_the_pinned_rack_model_is_the_trainers_input(tmp_path):
    p = replace(PARAMS, rack_inference_generation=3)
    expected = TagPaths(RACK_TAG, RACK_INFERENCE, tmp_path).onnx_path(3)
    assert value_net.train_inputs(p, tmp_path) == {RACK_INPUT: expected}
    assert SPEC.role("train").inputs.endswith(":train_inputs")


def test_the_pinned_rack_model_and_the_known_positions_are_the_match_slots_inputs(tmp_path):
    """A remote slot's mount has none of the exports, only the staged copy."""
    p = replace(PARAMS, rack_inference_generation=3)
    expected = TagPaths(RACK_TAG, RACK_INFERENCE, tmp_path).onnx_path(3)
    got = value_net.inputs(p, tmp_path)
    assert got[RACK_INPUT] == expected
    staged = {rel: src for rel, src in got.items() if rel != RACK_INPUT}
    assert set(staged.values()) == set(known_positions.files())
    assert all(rel.startswith(POSITIONS_INPUT_DIR + "/") for rel in staged)


def _ctx(mount: Path, sink=None, **overrides) -> WorkerContext:
    return WorkerContext(
        spec=SPEC,
        role=SPEC.role("match_eval"),
        tag="leaf",
        params=replace(PARAMS, rack_inference_generation=3, **overrides),
        worker_id="w0",
        threads=2,
        max_cycles=1,
        sink=sink,
        mount_root=mount,
    )


def test_an_export_plays_as_leafbot_under_hidden_leaves(tmp_path):
    leave = _leave_exports(tmp_path, [3]).onnx_path(3)
    model = tmp_path / "model_epoch_0010.onnx"
    spec, face_up = value_net.deepbot_player(
        _ctx(tmp_path, match_candidates=6, match_opp_leaves=8), model
    )
    assert spec == (
        f"--type=deepbot-endgame --value-model={model} --rack-inference={leave} "
        "--candidates=6 --opp-leaves=8 --name=model"
    )
    assert face_up is False


def test_the_match_role_plays_the_assigned_export_as_leafbot(tmp_path, monkeypatch):
    _leave_exports(tmp_path, [3])
    paths = _value_tag(tmp_path)
    inbox = paths.match_inbox_dir("w0")
    inbox.mkdir(parents=True)
    model = inbox / paths.onnx_path(20).name
    model.touch()
    played = []

    def fake_round(spec0, spec1, num_pairs, threads, seed, results_file, face_up_leaves):
        played.append((spec0, spec1, num_pairs, face_up_leaves))
        return RoundResult([0.5] * num_pairs, wins=num_pairs, draws=0, losses=num_pairs)

    analyzed = []

    def fake_analyze(positions, model_path, leave, opp_leaves, candidates, work, threads):
        analyzed.append((len(positions), model_path, opp_leaves, candidates))
        return {"candidates": candidates, "positions": {}}

    monkeypatch.setattr(runner.harness, "play_round", fake_round)
    monkeypatch.setattr(value_net.value_positions, "analyze", fake_analyze)
    ctx = _ctx(tmp_path, sink=LocalSink(paths.root), match_pairs=3, analysis_opp_leaves=64)
    assert value_net.run_match(ctx) == 0
    ((spec0, spec1, pairs, face_up),) = played
    assert spec0.startswith(f"--type=deepbot-endgame --value-model={model} ")
    assert (spec1, pairs, face_up) == ("--type=hastybot-endgame", 3, False)
    assert [p.name for p in paths.match_results_dir.glob("*.json")] == ["gen_000020-w0.json"]
    # The same export analyzed the known positions, delivered apart from the
    # results the controller ingests.
    assert analyzed == [(len(known_positions.load()), model, 64, 10)]
    delivered = paths.data_dir / value_positions.rel(20)
    assert json.loads(delivered.read_text())["generation"] == 20


def test_a_match_slot_needs_its_trunks_measured_gpu_memory_plus_the_build_scratch():
    need = {
        trunk: value_net.gpu_need(replace(PARAMS, trunk=trunk), "match_eval")
        for trunk in (TRUNK_CONV, TRUNK_TRANSFORMER)
    }
    assert value_net.VALUE_TRT_WORKSPACE_GB < need[TRUNK_CONV] < need[TRUNK_TRANSFORMER]
