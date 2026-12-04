"""The Positions tab's search columns (docs/plans/deep_bot.md, "The
Positions tab"): the labeled-turn search (engine sim/labeled_turn_search.h)
run at the known positions under the release an analysis is of, which the
measure role adds to the analysis it delivers. It is the self-play's search
with more deals, so the tab sets what the value network says of a move beside
what its training data would.

An analysis then carries `search`, the settings it ran with, and each
position's entry its own `search`, the searched candidates' values: each one's
win value averaged over the deals it got. A candidate the race stopped got
fewer, and its value leans low, since it stopped for looking bad.
"""

from pathlib import Path

from scribblez.deep_bot import known_positions


def settings(params) -> dict:
    """The analysis's search settings: the self-play search's, with
    `analysis_search_deals` deals."""
    return {
        "candidates": params.search_candidates,
        "deals": params.analysis_search_deals,
        "first_deals": params.search_first_deals,
        "plies": params.search_plies,
        "ply_moves": params.search_ply_moves,
        "race_sigmas": params.search_race_sigmas,
    }


def options(s: dict) -> list[str]:
    """Settings `s` as search_budget_tool's flags."""
    return [
        f"--search-candidates={s['candidates']}",
        f"--search-deals={s['deals']}",
        f"--first-deals={s['first_deals']}",
        f"--search-plies={s['plies']}",
        f"--ply-moves={s['ply_moves']}",
        f"--race-sigmas={s['race_sigmas']}",
    ]


def values(record: dict) -> dict[str, float]:
    """A search's value of each candidate, by move: its mean over its deals."""
    return {c["move"]: sum(c["deals"]) / len(c["deals"]) for c in record["candidates"]}


def add(
    doc: dict,
    positions: list[known_positions.Position],
    leaf: Path,
    leave: Path,
    s: dict,
    work: Path,
    threads: int,
) -> dict:
    """Analysis `doc` with the search under `leaf` and `leave` at each of
    `positions` (its positions, in order), run with settings `s`."""
    records = known_positions.search(positions, leaf, leave, options(s), work, threads)
    out = {**doc, "search": s, "positions": dict(doc["positions"])}
    for p, record in zip(positions, records, strict=True):
        out["positions"][p.id] = {**doc["positions"][p.id], "search": values(record)}
    return out
