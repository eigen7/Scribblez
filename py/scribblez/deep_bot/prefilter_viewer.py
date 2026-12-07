"""The data behind the prefilter viewer (web ?tool=prefilter): the test turns
a deep_bot tag kept as prefilter misses (data/prefilter_misses/,
deep_bot/prefilter.py), each with the moves behind its record.

A record holds only ranks and shortfalls, so each turn is valued again:
search_budget_tool --measure prefilter replays the game to it and runs
DeepBot's prefilter test there, on the release the game was played with,
which the miss's .belief header names (its rack inference model's
generation). The viewer then shows the value network's best moves outside
static equity's top K beside that top K.
"""

import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scribblez.deep_bot import RACK, VALUE, prefilter, release
from scribblez.deep_bot.position_view import scores_before, spelled
from scribblez.ffi import struct_dtype
from scribblez.paths import ENGINE_DIR, TagPaths
from scribblez.sim_survey_viewer import (
    TILE_SCORES,
    board_before,
    bonuses,
    gcg_events,
    last_move,
    opp_rack_count,
    tiles_json,
)

# The value network's best moves outside static equity's top K a position
# lists, at most.
OUTSIDE_SHOWN = 20


@dataclass(frozen=True)
class Miss:
    """A test turn whose value network's best ranked outside the top K: where
    it is, the release that played it, and its record (a PrefilterEntry)."""

    slog: Path
    game: int
    turn: int
    release: int
    record: np.void

    @property
    def name(self) -> str:
        return f"{self.slog.stem}-g{self.game}-turn{self.turn + 1}"


def played_release(slog: Path) -> int:
    """The release that played the miss .slog's games: the generation of the
    rack inference model its .belief sidecar was written with."""
    header = struct_dtype("BeliefFileHeader")
    path = slog.with_suffix(".belief")
    return int(
        np.frombuffer(path.read_bytes()[: header.itemsize], dtype=header)[0]["model_generation"]
    )


def newest_misses(paths: TagPaths, keep_k: int, count: int) -> list[Miss]:
    """The newest `count` test turns whose best ranked beyond `keep_k`, oldest
    first. File names start with their delivery's timestamp, so name order is
    time order."""
    misses_dir = paths.data_dir / prefilter.MISSES_DIR
    found: list[Miss] = []
    for path in sorted(misses_dir.glob(f"*{prefilter.SUFFIX}"), reverse=True):
        slog = path.with_suffix(".slog")
        entries = [e for e in prefilter.read(path) if e["best_rank"] > keep_k]
        if not entries:
            continue
        number = played_release(slog)
        for e in reversed(entries):
            found.append(Miss(slog, int(e["game"]), int(e["turn"]), number, e))
        if len(found) >= count:
            break
    return list(reversed(found[:count]))


def value_turns(paths: TagPaths, misses: list[Miss], work: Path, threads: int) -> list[dict]:
    """search_budget_tool's prefilter line of each miss, in order, each
    release's turns valued on that release's models."""
    by_release: dict[int, list[int]] = defaultdict(list)
    for i, m in enumerate(misses):
        by_release[m.release].append(i)
    lines: list[dict | None] = [None] * len(misses)
    work.mkdir(parents=True, exist_ok=True)
    for number, indices in sorted(by_release.items()):
        listed = work / f"release_{number}.txt"
        listed.write_text(
            "".join(f"{misses[i].slog} {misses[i].game} {misses[i].turn}\n" for i in indices)
        )
        out = work / f"release_{number}.jsonl"
        print(f"release {number}: valuing {len(indices)} turns", file=sys.stderr)
        subprocess.run(
            [
                str(ENGINE_DIR / "search_budget_tool"),
                "--measure", "prefilter",
                "--positions", str(listed),
                "--value-model", str(release.export_path(paths, number, VALUE)),
                "--rack-inference", str(release.export_path(paths, number, RACK)),
                "--out", str(out),
                "--threads", str(threads),
            ],
            check=True,
            stderr=subprocess.DEVNULL,
        )  # fmt: skip
        for i, line in zip(indices, out.read_text().splitlines(), strict=True):
            lines[i] = json.loads(line)
    return lines  # type: ignore[return-value]


def move_entries(line: dict, board: list[list[str | None]]) -> list[dict]:
    """Every legal move of the tool's `line`, in static equity's order, as the
    viewer draws it: its equity rank, value and shortfall from the best."""
    best = max(m["value"] for m in line["moves"] if m["value"] is not None)
    return [
        {
            "move": m["move"],
            "display": spelled(m["move"], board),
            "tiles": tiles_json(m["move"]),
            "equity_rank": rank,
            "score": m["score"],
            "equity": m["equity"],
            "value": m["value"],
            "shortfall": None if m["value"] is None else best - m["value"],
        }
        for rank, m in enumerate(line["moves"], 1)
    ]


def best_rank(moves: list[dict]) -> int:
    """The equity rank of the best value, the earliest on ties, as a record's."""
    valued = [m for m in moves if m["value"] is not None]
    return max(valued, key=lambda m: (m["value"], -m["equity_rank"]))["equity_rank"]


def position_entry(miss: Miss, line: dict, keep_k: int) -> dict:
    """The viewer's entry for one miss: the board before it, the record, the
    value network's best moves outside the top `keep_k` and the top
    `keep_k`."""
    text, turn = line["gcg"], miss.turn
    events = gcg_events(text)
    rack = events[turn][1]
    board = board_before(text, turn)
    moves = move_entries(line, board)
    outside = sorted(
        (m for m in moves if m["equity_rank"] > keep_k and m["value"] is not None),
        key=lambda m: -m["value"],
    )[:OUTSIDE_SHOWN]
    r = miss.record
    return {
        "name": miss.name,
        "release": miss.release,
        "turn": turn + 1,
        "mover": turn % 2,
        "rack": rack,
        "scores": scores_before(events, turn),
        "bag_size": line["bag"],
        "opp_rack_count": opp_rack_count(board, rack, line["bag"]),
        "board": board,
        "last_move": last_move(text, turn),
        "played": " ".join(events[turn][2:4])
        if not events[turn][2].startswith("-")
        else events[turn][2],
        "legal": len(moves),
        "valued": sum(m["value"] is not None for m in moves),
        "exploring": bool(r["exploring"]),
        "record_best_rank": int(r["best_rank"]),
        "best_rank": best_rank(moves),
        "record_shortfall": {
            str(k): float(s) for k, s in zip(prefilter.ks(), r["shortfall"].tolist(), strict=True)
        },
        "outside": outside,
        "top": moves[:keep_k],
    }


def viewer_data(paths: TagPaths, keep_k: int, count: int, work: Path, threads: int) -> dict:
    """Everything the viewer loads: the tag's newest `count` misses, oldest
    first."""
    misses = newest_misses(paths, keep_k, count)
    lines = value_turns(paths, misses, work, threads)
    return {
        "tag": paths.tag,
        "keep_k": keep_k,
        "bonuses": bonuses(),
        "tile_scores": TILE_SCORES,
        "positions": [
            position_entry(m, line, keep_k) for m, line in zip(misses, lines, strict=True)
        ],
    }
