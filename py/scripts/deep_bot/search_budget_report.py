"""Summarizes engine/apps/search_budget_tool.cpp's measurements: phase 0 of
docs/plans/deep_bot.md.

    python -m scripts.deep_bot.search_budget_report --moves moves.jsonl
        --spread spread.jsonl --throughput throughput.jsonl

Each input is optional; each prints its own tables.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict

import numpy as np

# Bag sizes at the turn, for the spread's breakdown: early, middle and late.
BAG_BUCKETS = [(50, 100, "bag 50+"), (20, 49, "bag 20-49"), (1, 19, "bag 1-19")]
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
# Draws per candidate the plan's variance arithmetic assumes (R ~ 6).
PLAN_DRAWS = 6


def read_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def quantile_row(values):
    q = np.quantile(values, QUANTILES)
    return " ".join(f"{v:7.0f}" for v in q) + f" {np.mean(values):7.0f} {max(values):7d}"


def report_moves(path):
    turns = read_lines(path)
    legal = [t["plays"] + t["exchanges"] for t in turns]
    header = " ".join(f"{'p' + str(round(q * 100)):>7}" for q in QUANTILES)
    print(f"## Legal moves per turn ({len(turns)} turns with tiles in the bag)\n")
    print(f"{'turns':<24} {'share':>6} {header} {'mean':>7} {'max':>7}")
    print(f"{'all':<24} {1:6.1%} {quantile_row(legal)}")
    for blanks in sorted({t["blanks"] for t in turns}):
        sub = [n for n, t in zip(legal, turns, strict=True) if t["blanks"] == blanks]
        label = f"{blanks} blank(s) on the rack"
        print(f"{label:<24} {len(sub) / len(turns):6.1%} {quantile_row(sub)}")
    plays = [t["plays"] for t in turns]
    print(f"{'plays only':<24} {1:6.1%} {quantile_row(plays)}")
    per_game = defaultdict(int)
    for n, t in zip(legal, turns, strict=True):
        per_game[t["file"], t["game"]] += n
    games = list(per_game.values())
    print(
        f"\nPer game, summed over those turns ({len(games)} games): "
        f"mean {statistics.mean(games):.0f}, median {statistics.median(games):.0f}"
    )


def bag_label(bag):
    return next(label for lo, hi, label in BAG_BUCKETS if lo <= bag <= hi)


def spread_stats(lines, k):
    """The per-deal spread at ply count `k` over `lines`' candidates: the RMS
    and median of each candidate's SD across deals; the RMS SD across deals of
    each candidate's difference from the top static-equity candidate (what a
    race compares); and the share of deals that ended before the cutoff."""
    sds, diff_vars, ended, deals = [], [], 0, 0
    for line in lines:
        cands = line["candidates"]
        top = np.array(cands[0]["values"][k])
        for c in cands:
            v = np.array(c["values"][k])
            sds.append(float(np.std(v)))
            ended += c["ended"][k]
            deals += len(v)
        diff_vars.extend(float(np.var(np.array(c["values"][k]) - top)) for c in cands[1:])
    rms = math.sqrt(statistics.mean(s * s for s in sds))
    diff_rms = math.sqrt(statistics.mean(diff_vars)) if diff_vars else float("nan")
    return rms, statistics.median(sds), diff_rms, ended / deals


def report_spread(path):
    lines = read_lines(path)
    plies = list(lines[0]["candidates"][0]["values"])
    cands = statistics.mean(len(line["candidates"]) for line in lines)
    deals = len(lines[0]["candidates"][0]["values"][plies[0]])
    print(
        f"\n## Cutoff value's spread across deals ({len(lines)} turns, "
        f"{cands:.1f} candidates each, {deals} deals)\n"
    )
    print(
        f"{'turns':<10} {'n':>5} {'k':>3} {'SD (RMS)':>9} {'SD (med)':>9} "
        f"{'diff SD':>8} {'ended':>6} {f'var@R={PLAN_DRAWS}':>9}"
    )
    groups = [("all", lines)] + [
        (label, [line for line in lines if bag_label(line["bag"]) == label])
        for _, _, label in BAG_BUCKETS
    ]
    for label, sub in groups:
        if not sub:
            continue
        for k in plies:
            rms, med, diff, ended = spread_stats(sub, k)
            print(
                f"{label:<10} {len(sub):5d} {k:>3} {rms:9.3f} {med:9.3f} {diff:8.3f} "
                f"{ended:6.1%} {rms * rms / PLAN_DRAWS:9.4f}"
            )


def report_throughput(path):
    lines = read_lines(path)
    print(f"\n## Leaf throughput ({lines[0]['leaves']} legal-move leaves)\n")
    print(f"{'batch':>6} {'evals/s':>9}")
    for line in lines:
        print(f"{line['batch']:6d} {line['evals_per_s']:9.0f}")
    print(f"\nHost leaf builds, one thread: {lines[0]['host_leaf_builds_per_s']:.0f}/s")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--moves", help="search_budget_tool --measure moves output")
    parser.add_argument("--spread", help="search_budget_tool --measure spread output")
    parser.add_argument("--throughput", help="search_budget_tool --measure throughput output")
    args = parser.parse_args()
    if args.moves:
        report_moves(args.moves)
    if args.spread:
        report_spread(args.spread)
    if args.throughput:
        report_throughput(args.throughput)


if __name__ == "__main__":
    main()
