"""The value_net_hasty_rollouts workload (workloads/value_net_hasty_rollouts.py)
and the rollout files it writes (value_net/hasty_rollouts.py): the
rack inference model is
pinned at task creation, the slot computes each known position once, as the
network's analysis would ask it but over the monte-carlo leaf, the controller
finishes it once every position is in, and the copy to the repo keeps only the
rollouts of the current GCGs."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from cloud.sinks import LocalSink
from scribblez import params
from scribblez.deep_bot import known_positions
from scribblez.paths import TagPaths
from scribblez.value_net import hasty_rollouts
from scribblez.workloads import value_net_hasty_rollouts
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.value_net_hasty_rollouts import (
    RACK_INFERENCE,
    RACK_INPUT,
    ROLE,
    SPEC,
    ValueNetHastyRolloutsParams,
)
from scribblez.workloads.worker import WorkerStopped

RACK_TAG = "li"
PARAMS = ValueNetHastyRolloutsParams(rack_inference_tag=RACK_TAG, rack_inference_generation=3)


def _leave_exports(mount: Path, gens: list[int]) -> TagPaths:
    paths = TagPaths(RACK_TAG, RACK_INFERENCE, mount)
    paths.onnx_dir.mkdir(parents=True, exist_ok=True)
    for g in gens:
        paths.onnx_path(g).write_bytes(b"onnx")
    return paths


def _tag(mount: Path) -> TagPaths:
    return SPEC.paths("t", mount)


def test_the_rack_model_pins_its_latest_export(tmp_path):
    _leave_exports(tmp_path, [3, 5])
    latest = replace(PARAMS, rack_inference_generation=-1)
    pinned = value_net_hasty_rollouts.finalize(SPEC, _tag(tmp_path), latest)
    assert pinned.rack_inference_generation == 5


@pytest.mark.parametrize(
    "changes", [{"rack_inference_tag": ""}, {"rack_inference_generation": 4}, {"playouts": 0}]
)
def test_a_tag_without_a_usable_setup_is_refused_at_creation(tmp_path, changes):
    _leave_exports(tmp_path, [3, 5])
    with pytest.raises(params.ParamsError):
        value_net_hasty_rollouts.finalize(SPEC, _tag(tmp_path), replace(PARAMS, **changes))


def test_the_rack_model_and_the_known_positions_are_the_inputs(tmp_path):
    got = value_net_hasty_rollouts.inputs(PARAMS, tmp_path)
    assert got.pop(RACK_INPUT) == TagPaths(RACK_TAG, RACK_INFERENCE, tmp_path).onnx_path(3)
    assert set(got.values()) == set(known_positions.files())


def _ctx(mount: Path) -> WorkerContext:
    paths = _tag(mount)
    return WorkerContext(
        spec=SPEC,
        role=SPEC.role(ROLE),
        tag="t",
        params=PARAMS,
        worker_id="w0",
        threads=2,
        max_cycles=0,
        sink=LocalSink(paths.root),
        mount_root=mount,
    )


def _fake_compute(asked: list):
    def compute(position, leave, run, work, threads):
        asked.append(position.id)
        return {
            "id": position.id,
            "gcg_hash": hasty_rollouts.gcg_hash(position),
            "run": run,
            "seconds": 1.0,
            "values": {"m": 0.5},
        }

    return compute


def _stop(seconds):
    raise WorkerStopped


def test_the_slot_computes_each_position_once_then_idles(tmp_path, monkeypatch):
    _leave_exports(tmp_path, [3])
    asked: list[str] = []
    monkeypatch.setattr(hasty_rollouts, "compute", _fake_compute(asked))
    monkeypatch.setattr(value_net_hasty_rollouts.time, "sleep", _stop)
    positions = known_positions.load()
    ctx = _ctx(tmp_path)
    paths = _tag(tmp_path)
    assert not value_net_hasty_rollouts.complete(SPEC, paths, PARAMS)
    assert value_net_hasty_rollouts.run_rollouts(ctx) == 0
    assert asked == [p.id for p in positions]
    assert value_net_hasty_rollouts.complete(SPEC, paths, PARAMS)
    doc = json.loads((paths.data_dir / hasty_rollouts.rel(positions[0])).read_text())
    assert doc["run"] == value_net_hasty_rollouts.run_settings(PARAMS)
    # A restarted slot has nothing left to compute.
    asked.clear()
    assert value_net_hasty_rollouts.run_rollouts(ctx) == 0
    assert asked == []


class _Hooks:
    def __init__(self, paths: TagPaths):
        self.paths = paths
        self.finished: list[str] = []

    def finish(self, role: str):
        self.finished.append(role)


class _Task:
    params = {"rack_inference_tag": RACK_TAG, "rack_inference_generation": 3}


def test_the_controller_finishes_the_slot_once_every_position_is_in(tmp_path, monkeypatch):
    _leave_exports(tmp_path, [3])
    hooks = _Hooks(_tag(tmp_path))
    value_net_hasty_rollouts.tick(SPEC, _Task(), hooks)
    assert hooks.finished == []
    monkeypatch.setattr(hasty_rollouts, "compute", _fake_compute([]))
    monkeypatch.setattr(value_net_hasty_rollouts.time, "sleep", _stop)
    value_net_hasty_rollouts.run_rollouts(_ctx(tmp_path))
    value_net_hasty_rollouts.tick(SPEC, _Task(), hooks)
    assert hooks.finished == [ROLE]


def _write_rollouts(data_dir: Path, position, run: dict, gcg_hash: str | None = None):
    path = data_dir / hasty_rollouts.rel(position)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": position.id,
        "gcg_hash": gcg_hash or hasty_rollouts.gcg_hash(position),
        "run": run,
        "seconds": 1.0,
        "values": {"m": 0.25},
    }
    path.write_text(json.dumps(doc))


def test_the_copy_keeps_the_rollouts_of_the_current_gcgs(tmp_path):
    a, b, c = known_positions.load()[:3]
    run = value_net_hasty_rollouts.run_settings(PARAMS)
    _write_rollouts(tmp_path, a, run)
    _write_rollouts(tmp_path, b, run, gcg_hash="stale")
    doc, skipped = hasty_rollouts.collect(tmp_path, [a, b, c])
    kept = {a.id: {"gcg_hash": hasty_rollouts.gcg_hash(a), "values": {"m": 0.25}}}
    assert doc == {"run": run, "positions": kept}
    assert skipped == [b.id, c.id]


def test_the_copy_refuses_rollouts_of_different_runs(tmp_path):
    a, b = known_positions.load()[:2]
    _write_rollouts(tmp_path, a, value_net_hasty_rollouts.run_settings(PARAMS))
    _write_rollouts(tmp_path, b, value_net_hasty_rollouts.run_settings(replace(PARAMS, playouts=8)))
    with pytest.raises(ValueError):
        hasty_rollouts.collect(tmp_path, [a, b])
