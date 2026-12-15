"""The cross-check gap check (docs/plans/deep_bot_action_values.md, "The
cross-check gap"): how much the value network's ranking of a turn's moves
moves when each post-move row's cross-check planes are replaced by the
position's pre-move ones, every square the move filled cleared. That is all
the action-value network knows of them, so a ranking that barely moves says
the student needs no cross-check input. One-sided: a ranking that moves a lot
may partly be the network reading planes it never trained on.

Reads crosscheck_gap_tool's output and a deep_bot checkpoint holding a value
unit:

  crosscheck_gap.py --rows dir/ --checkpoint state/gen_000420/model.pt

Also checks the design's claim about where a move changes cross-checks: at
most 2K + 2 squares for K tiles placed, each on one axis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scribblez.deep_bot import VALUE
from scribblez.deep_bot.units import seed_part
from scribblez.value_net.model import ValueNetModel, ValueNetShape

BATCH = 2048
LETTER_PLANES = 26
AXIS_PLANES = 26
# rows_meta.i32's columns.
TURN, EQUITY_RANK, SCORE, TILES, EQUITY_MILLI = range(5)


def load_rows(root: Path) -> dict:
    meta = json.loads((root / "meta.json").read_text())
    rows, turns = meta["rows"], meta["turns"]
    cells = 225
    return {
        "meta": meta,
        "spatial": np.memmap(
            root / "rows_spatial.u8", np.uint8, "r", shape=(rows, meta["spatial_planes"], cells)
        ),
        "scalar": np.fromfile(root / "rows_scalar.f32", np.float32).reshape(rows, -1),
        "move": np.fromfile(root / "rows_meta.i32", np.int32).reshape(rows, meta["meta_ints"]),
        "premove": np.fromfile(root / "premove.u8", np.uint8).reshape(
            turns, 2 * AXIS_PLANES, cells
        ),
    }


def load_value_net(path: Path, device) -> ValueNetModel:
    config, weights = seed_part(torch.load(path, map_location=device, weights_only=False), VALUE)
    shape = ValueNetShape(
        trunk=config["trunk"],
        width=config["width"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        normalize_scalar=config["normalize_scalar"],
    )
    model = ValueNetModel(shape).to(device)
    model.load_state_dict(weights)
    return model.eval()


def stale(spatial: torch.Tensor, premove: torch.Tensor, plane0: int) -> torch.Tensor:
    """`spatial` (B, planes, 225) with its cross-check planes replaced by
    `premove` (B, 52, 225), cleared on the squares the row's board fills."""
    occupied = spatial[:, :LETTER_PLANES].amax(dim=1, keepdim=True)
    out = spatial.clone()
    out[:, plane0 : plane0 + 2 * AXIS_PLANES] = premove * (1 - occupied)
    return out


def win_values(model: ValueNetModel, spatial: torch.Tensor, scalar: torch.Tensor) -> torch.Tensor:
    wld = torch.softmax(model(spatial.unflatten(2, (15, 15)), scalar)["wld"].float(), dim=1)
    return wld[:, 0] + 0.5 * wld[:, 1]


def changed_squares(fresh: torch.Tensor, old: torch.Tensor, plane0: int) -> tuple:
    """Per row, the squares whose cross-checks differ, and of those the ones
    that differ on both axes."""
    diff = fresh[:, plane0 : plane0 + 2 * AXIS_PLANES] != old[:, plane0 : plane0 + 2 * AXIS_PLANES]
    h = diff[:, :AXIS_PLANES].any(dim=1)
    v = diff[:, AXIS_PLANES:].any(dim=1)
    return (h | v).sum(dim=1), (h & v).sum(dim=1)


@torch.no_grad()
def evaluate(rows: dict, model: ValueNetModel, device) -> dict:
    """Each row's value with its own planes and the stale ones, and the
    changed-square counts."""
    plane0 = rows["meta"]["cross_check_plane0"]
    premove = torch.from_numpy(rows["premove"]).to(device).float()
    n = len(rows["scalar"])
    out = {k: np.empty(n, np.float64) for k in ("fresh", "stale")}
    out |= {k: np.empty(n, np.int64) for k in ("changed", "both_axes")}
    for first in range(0, n, BATCH):
        sl = slice(first, min(n, first + BATCH))
        spatial = torch.from_numpy(np.asarray(rows["spatial"][sl])).to(device).float()
        scalar = torch.from_numpy(rows["scalar"][sl]).to(device)
        turn = torch.from_numpy(rows["move"][sl, TURN]).to(device).long()
        old = stale(spatial, premove[turn], plane0)
        out["fresh"][sl] = win_values(model, spatial, scalar).cpu().numpy()
        out["stale"][sl] = win_values(model, old, scalar).cpu().numpy()
        changed, both = changed_squares(spatial, old, plane0)
        out["changed"][sl] = changed.cpu().numpy()
        out["both_axes"][sl] = both.cpu().numpy()
    return out


def turn_readings(fresh: np.ndarray, stale: np.ndarray, equity_rank: np.ndarray) -> dict:
    """One turn's: whether the stale planes pick the fresh planes' best, the
    fresh value given up by their pick, and the same two for static equity."""
    best = fresh.max()
    stale_pick = int(stale.argmax())
    equity_pick = int(equity_rank.argmin())
    return {
        "agree": float(stale_pick == int(fresh.argmax())),
        "shortfall": best - fresh[stale_pick],
        "equity_agree": float(equity_pick == int(fresh.argmax())),
        "equity_shortfall": best - fresh[equity_pick],
        "top_rank_under_stale": int((stale > stale[int(fresh.argmax())]).sum()),
    }


def report(rows: dict, values: dict):
    move = rows["move"]
    tiles = move[:, TILES]
    bound = np.where(tiles > 0, 2 * tiles + 2, 0)
    over = int((values["changed"] > bound).sum())
    print(f"rows {len(tiles)}, turns {rows['meta']['turns']}")
    print(f"changed squares: mean {values['changed'].mean():.2f}, rows over 2K+2: {over}, ")
    print(f"  rows with a square changed on both axes: {int((values['both_axes'] > 0).sum())}")
    plays = tiles > 0
    delta = np.abs(values["fresh"] - values["stale"])
    print(
        f"|value change|, plays: mean {delta[plays].mean():.4f}, "
        f"p90 {np.quantile(delta[plays], 0.9):.4f}, max {delta[plays].max():.4f}"
    )
    turns = [
        turn_readings(values["fresh"][m], values["stale"][m], move[m, EQUITY_RANK])
        for m in (move[:, TURN] == t for t in range(rows["meta"]["turns"]))
    ]
    for key in ("agree", "shortfall", "equity_agree", "equity_shortfall"):
        x = np.array([t[key] for t in turns])
        print(f"{key}: mean {x.mean():.4f}, p90 {np.quantile(x, 0.9):.4f}, max {x.max():.4f}")
    ranks = np.array([t["top_rank_under_stale"] for t in turns])
    print(
        f"fresh best's rank under stale planes: median {np.median(ranks):.0f}, "
        f"p90 {np.quantile(ranks, 0.9):.0f}, max {ranks.max()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    rows = load_rows(args.rows)
    report(rows, evaluate(rows, load_value_net(args.checkpoint, device), device))


if __name__ == "__main__":
    main()
