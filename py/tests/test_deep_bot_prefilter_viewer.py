"""The prefilter viewer's data (scribblez/deep_bot/prefilter_viewer.py): the
newest misses of a tag's prefilter_misses/, each named with the release its
.belief header gives, and a miss's entry built from search_budget_tool's
prefilter line. The files are written through the engine's struct layout;
the tool's line is written by hand, since valuing needs TensorRT."""

from pathlib import Path

import numpy as np
from scribblez.deep_bot import prefilter
from scribblez.deep_bot.prefilter_viewer import Miss, newest_misses, position_entry
from scribblez.ffi import format_layout, struct_dtype
from scribblez.paths import TagPaths

KEEP_K = 2


def _write_miss_file(misses_dir: Path, stem: str, release: int, ranks: list[int]):
    """A miss .slog's .prefilter, one turn per rank in game 0, and its
    .belief header naming `release`."""
    constants = format_layout()["constants"]["prefilter"]
    header = np.zeros(1, dtype=struct_dtype("PrefilterFileHeader"))
    header["magic"], header["version"] = constants["magic"], constants["version"]
    header["num_turns"], header["ks"] = len(ranks), constants["ks"]
    entries = np.zeros(len(ranks), dtype=struct_dtype("PrefilterEntry"))
    for i, rank in enumerate(ranks):
        entries[i]["turn"], entries[i]["best_rank"] = 2 * i, rank
    (misses_dir / f"{stem}.prefilter").write_bytes(header.tobytes() + entries.tobytes())
    belief = np.zeros(1, dtype=struct_dtype("BeliefFileHeader"))
    belief["model_generation"] = release
    (misses_dir / f"{stem}.belief").write_bytes(belief.tobytes())


def test_newest_misses_take_the_newest_files_and_their_releases(tmp_path):
    paths = TagPaths("t", "deep_bot", tmp_path)
    misses_dir = paths.data_dir / prefilter.MISSES_DIR
    misses_dir.mkdir(parents=True)
    _write_miss_file(misses_dir, "100-local", 3, [5, 1, 9])  # turns 0 and 4 miss
    _write_miss_file(misses_dir, "200-local", 4, [7])
    found = newest_misses(paths, KEEP_K, 2)
    assert [(m.slog.name, m.turn, m.release) for m in found] == [
        ("100-local.slog", 4, 3),
        ("200-local.slog", 0, 4),
    ]


# The board before turn 1 holds CAB; the mover holds AXE?QRS and plays AX.
GCG = """#character-encoding UTF-8
>p0: ABCDEFG 8H CAB +14 14
>p1: AXE?QRS 9G AX +20 20
"""


def test_position_entry_lists_the_best_outside_the_top_k_and_the_top_k():
    record = np.zeros(1, dtype=struct_dtype("PrefilterEntry"))[0]
    record["best_rank"], record["shortfall"] = 3, [0.1, 0.05, 0, 0, 0]
    line = {
        "bag": 70,
        "gcg": GCG,
        "moves": [  # static equity's order
            {"move": "9G AX", "score": 20, "equity": 25.0, "value": 0.40},
            {"move": "I7 XI", "score": 18, "equity": 20.0, "value": 0.45},
            {"move": "I8 .X", "score": 5, "equity": 9.0, "value": 0.55},
            {"move": "J5 ?S", "score": 2, "equity": 1.0, "value": None},
            {"move": "-QX", "score": 0, "equity": 0.5, "value": 0.50},
        ],
    }
    miss = Miss(Path("x.slog"), 0, 1, 7, record)
    entry = position_entry(miss, line, KEEP_K)
    assert entry["rack"] == "AXE?QRS"
    assert entry["scores"] == [14, 0]
    assert entry["played"] == "9G AX"
    assert entry["board"][7][7:10] == ["C", "A", "B"]
    assert (entry["legal"], entry["valued"]) == (5, 4)
    assert entry["best_rank"] == entry["record_best_rank"] == 3
    # Outside the top 2, by value: the blank rule's move is left out.
    assert [m["display"] for m in entry["outside"]] == ["I8 (A)X", "exch QX"]
    assert [m["equity_rank"] for m in entry["top"]] == [1, 2]
    assert round(entry["top"][1]["shortfall"], 6) == 0.1
