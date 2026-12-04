"""The held-out belief read (docs/plans/deep_bot_belief_value_net.md, "The held-out
read"): on a fixed subsample of held-out value network rows, the log loss of the mover's
expected score three ways:

  belief  the row in belief mode, the opponent's leave as the mover's belief
          about it: one evaluation;
  known   the row with the opponent's true leave, which no reading of the
          belief can beat;
  drawn   the mean expected score over the rows of the held-out .belief
          sidecars' stored draws, DeepBot's average over its opponent leaves.

Belief against drawn is what phase 2 measures: whether one belief-mode
evaluation values a leaf as well as DeepBot's average over its draws.

The rows are those whose turn begins with tiles in the bag, the turns a
.belief sidecar holds entries for. Past them the opponent holds every unseen
tile, so the three ways read the same row.
"""

from pathlib import Path

import numpy as np
import torch

from scribblez import ffi
from scribblez.dataset import row_layout, slice_row_batch
from scribblez.value_net.beliefs import HOLDOUT_DRAWS
from scribblez.value_net.evaluation import expected_score_logloss

TASK = "value_net"
# The held-out rows read, a fixed subsample.
POSITIONS = 2000
SEED = 1
# Positions decoded at once: each is 2 + HOLDOUT_DRAWS rows.
CHUNK = 64


def _region_rows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The (game, turn) of every value network row of the .slog at `path`
    whose turn begins with tiles in the bag."""
    header = ffi.struct_dtype("SlogFileHeader")
    num_games = int(np.fromfile(path, header, count=1)[0]["num_games"])
    metas = np.fromfile(
        path, ffi.struct_dtype("SlogGameMetadata"), count=num_games, offset=header.itemsize
    )
    games, turns = [], []
    for g, meta in enumerate(metas):
        # The value network rows stop before the game's last turn (BlockDecoder::row_turns).
        end = min(int(meta["eligible_end"]), int(meta["num_turns"]) - 1)
        span = np.arange(int(meta["eligible_begin"]), end)
        games.append(np.full(len(span), g))
        turns.append(span)
    return np.concatenate(games), np.concatenate(turns)


def positions(slogs: list[Path], count: int = POSITIONS, seed: int = SEED):
    """The subsample: per .slog, (path, games, turns), `count` rows in all (or
    every row, if fewer), the same for the same files."""
    regions = [_region_rows(p) for p in slogs]
    sizes = np.array([len(games) for games, _ in regions])
    chosen = np.random.default_rng(seed).permutation(int(sizes.sum()))[:count]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    out = []
    for path, (games, turns), lo, hi in zip(slogs, regions, bounds[:-1], bounds[1:], strict=True):
        local = np.sort(chosen[(chosen >= lo) & (chosen < hi)] - lo)
        if len(local):
            out.append((path, games[local], turns[local]))
    return out


def _expected(model, rows: np.ndarray, layout, device) -> tuple[np.ndarray, np.ndarray]:
    """The model's expected score for each decoded row, and its outcome."""
    raw = slice_row_batch(rows, *layout)
    out = model(raw["input_spatial"].to(device), raw["input_scalar"].to(device))
    probs = torch.softmax(out["wld"].float(), dim=1).cpu().numpy()
    wld = raw["wld"].numpy()
    return probs[:, 0] + 0.5 * probs[:, 1], wld[:, 0] + 0.5 * wld[:, 1]


def _way_expected(model, path: Path, games, turns, opp_leave: int, layout, device):
    """_expected of the rows that read `opp_leave` (ffi.decode_rows')."""
    rows = ffi.decode_rows(path, games, turns, task=TASK, opp_leave=opp_leave)
    return _expected(model, rows, layout, device)


def _chunk_expected(model, path: Path, games, turns, layout, device) -> dict[str, np.ndarray]:
    """One chunk of positions' expected scores each way, and their outcomes."""
    at = (model, path, games, turns)
    known, outcome = _way_expected(*at, ffi.OPP_LEAVE_TRUE, layout, device)
    belief, _ = _way_expected(*at, ffi.OPP_LEAVE_BELIEF, layout, device)
    draws = [_way_expected(*at, i, layout, device)[0] for i in range(HOLDOUT_DRAWS)]
    return {"known": known, "belief": belief, "drawn": np.mean(draws, axis=0), "outcome": outcome}


@torch.no_grad()
def read(model, slogs: list[Path], device) -> dict[str, float]:
    """The read over the subsample of `slogs` (the held-out set's, each with
    its .belief sidecar and HOLDOUT_DRAWS stored draws): each way's mean log
    loss, eval_belief_read_<way>, and the row count."""
    model.eval()
    layout = row_layout(ffi.task_input_shapes(TASK), ffi.task_target_shapes(TASK))
    parts: dict[str, list[np.ndarray]] = {}
    for path, games, turns in positions(slogs):
        for lo in range(0, len(games), CHUNK):
            sl = slice(lo, lo + CHUNK)
            chunk = _chunk_expected(model, path, games[sl], turns[sl], layout, device)
            for key, value in chunk.items():
                parts.setdefault(key, []).append(value)
    rows = {k: np.concatenate(v) for k, v in parts.items()}
    m = {
        f"eval_belief_read_{way}": float(expected_score_logloss(rows[way], rows["outcome"]).mean())
        for way in ("belief", "known", "drawn")
    }
    return {**m, "eval_belief_read_rows": float(len(rows["outcome"]))}
