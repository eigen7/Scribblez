"""The prefilter research's data (scribblez/deep_bot/prefilter.py): a
generation's .prefilter records summarize into the turns at each (A, B), each
cutoff's misses and shortfalls, the exploratory turns and the share of moves
valued. The .prefilter files are written here through the engine's own struct
layout; the engine's tests cover its writer and its kept misses, and
test_deep_bot_workload.py their delivery."""

from pathlib import Path

import numpy as np
import pytest
from scribblez.deep_bot import prefilter
from scribblez.ffi import format_layout, struct_dtype


def _write(path: Path, rows: list[tuple[int, int, list[float]]]):
    """A .prefilter of `rows` (best_rank, bag, shortfalls), one turn each, of
    500 legal moves of which 400 valued, every other turn exploratory."""
    constants = format_layout()["constants"]["prefilter"]
    header = np.zeros(1, dtype=struct_dtype("PrefilterFileHeader"))
    header["magic"], header["version"] = constants["magic"], constants["version"]
    header["num_turns"], header["ks"] = len(rows), constants["ks"]
    entries = np.zeros(len(rows), dtype=struct_dtype("PrefilterEntry"))
    for i, (rank, bag, shortfall) in enumerate(rows):
        entries[i]["turn"], entries[i]["bag"], entries[i]["legal"] = i, bag, 500
        entries[i]["valued"], entries[i]["exploring"] = 400, i % 2 == 0
        entries[i]["best_rank"], entries[i]["shortfall"] = rank, shortfall
    path.write_bytes(header.tobytes() + entries.tobytes())


@pytest.fixture
def gen_dir(tmp_path) -> Path:
    """Two chunks: one whose best is always static equity's top 3, one with a
    turn whose best ranks 30th."""
    d = tmp_path / "gen_000003"
    d.mkdir()
    _write(d / "a.prefilter", [(1, 80, [0.0] * 5), (3, 40, [0.0] * 5)])
    _write(d / "b.prefilter", [(30, 40, [0.02, 0.02, 0.01, 0.0, 0.0]), (1, 9, [0.0] * 5)])
    return d


def test_ks_are_the_engines():
    assert prefilter.ks() == [5, 10, 20, 50, 100]


def test_a_generation_summarizes_into_counts_misses_and_shortfalls(gen_dir):
    s = prefilter.summary(prefilter.entries(gen_dir))
    assert s["turns"] == 4
    assert s["exploring_turns"] == 2
    assert s["valued_share"] == pytest.approx(0.8)
    assert s["counts"] == [[1, 9, 1], [1, 80, 1], [3, 40, 1], [30, 40, 1]]
    assert s["shortfall"]["5"]["misses"] == 1 and s["shortfall"]["50"]["misses"] == 0
    assert s["shortfall"]["5"]["sum"] == pytest.approx(0.02)
    assert s["shortfall"]["5"]["hist"] == [3, 0, 0, 1, 0, 0]
    m = prefilter.metrics(s)
    assert m["prefilter_turns"] == 4
    assert m["prefilter_miss_k10"] == pytest.approx(0.25)
    assert m["prefilter_shortfall_k20"] == pytest.approx(0.01 / 4)


def test_an_empty_generation_summarizes_to_no_turns(tmp_path):
    s = prefilter.summary(prefilter.entries(tmp_path))
    assert s["turns"] == 0 and s["counts"] == []
    assert prefilter.metrics(s)["prefilter_miss_k5"] == 0.0
