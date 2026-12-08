"""The match_arms role: a slot plays the rounds the controller assigns it,
each a slice of one arm's pairs against the experiment's opponent.

The controller (arms_dispatch.py) spreads the rounds over the slots and
records what they deliver, so this runner needs only its inbox and the files
its player specs name (workloads/match_arms.py's inputs), and runs on a
machine with neither the database nor the other rounds' games:

    data/match_inbox/<worker_id>/assigned/<first pair>-<arm>.json
        play <arm>'s round of pairs from <first pair> on

A round plays from seed + <first pair>, whichever slot has it, so every arm
faces the same deals pair for pair (common random numbers). The slot delivers
the round's games as one .slog and then its record (its play time), and
renames the assignment with DONE_SUFFIX; it stays until the controller has
the round (match_eval/dispatch.py explains why). An interrupted round leaves
its assignment unplayed, and the next start replays it from the same seed.
"""

import json
import shutil
import time
from pathlib import Path

from scribblez.match_eval import harness
from scribblez.paths import DONE_SUFFIX, MATCH_GAMES_DIR, MATCH_RESULTS_DIR
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.match_arms import localized, pairs_in_round, parse_arms
from scribblez.workloads.worker import WorkerStats, WorkerStopped

# Inbox poll interval while idle (match_eval/runner.py's reasoning).
POLL_SECONDS = 1

ASSIGNED_DIR = "assigned"


def round_stem(arm: str, first_pair: int) -> str:
    """The name a round's assignment and its delivered files share."""
    return f"{first_pair:06d}-{arm}"


def parse_stem(stem: str) -> tuple[str, int]:
    """The (arm, first pair) a round's stem stands for. Arm names may hold
    '-', so the split is at the first."""
    first_pair, _, arm = stem.partition("-")
    return arm, int(first_pair)


def assignment_name(arm: str, first_pair: int) -> str:
    return f"{round_stem(arm, first_pair)}.json"


def parse_assignment(name: str) -> tuple[str, int]:
    """The round an assignment, played or not, stands for."""
    return parse_stem(name.removesuffix(DONE_SUFFIX).removesuffix(".json"))


def assigned_round(inbox: Path) -> tuple[str, int] | None:
    """The round this slot is to play, the first by name of several; None
    while idle."""
    names = sorted(p.name for p in (inbox / ASSIGNED_DIR).glob("*.json"))
    return parse_assignment(names[0]) if names else None


def play_round(ctx: WorkerContext, stats_rec: WorkerStats, arm_name: str, first_pair: int):
    """Play `arm_name`'s round of pairs from `first_pair` and deliver it: its
    games as one .slog (MAX_ROUND_PAIRS keeps a round in one), then the
    record that announces them."""
    p = ctx.params
    (arm,) = [a for a in parse_arms(p.arms) if a.name == arm_name]
    pairs = pairs_in_round(p, first_pair)
    work = ctx.tag_paths().work_dir(ctx.worker_id)
    staging = work / "round_games"
    shutil.rmtree(staging, ignore_errors=True)  # a stopped round's
    t0 = time.monotonic()
    result = harness.play_round(
        localized(ctx, arm.player_spec),
        localized(ctx, p.opponent),
        num_pairs=pairs,
        threads=ctx.threads,
        seed=p.seed + first_pair,
        results_file=work / "match_results.jsonl",
        face_up_leaves=p.face_up_leaves,
        slog_dir=staging,
    )
    elapsed = time.monotonic() - t0
    (games,) = staging.glob("*.slog")
    stem = round_stem(arm_name, first_pair)
    record = work / f"{stem}.json"
    record.write_text(json.dumps({"elapsed_s": elapsed}) + "\n")
    nbytes = ctx.sink.deliver(games, f"{MATCH_GAMES_DIR}/{stem}.slog")
    nbytes += ctx.sink.deliver(record, f"{MATCH_RESULTS_DIR}/{stem}.json")
    stats_rec.cycle_done({"match_s": elapsed}, units=2 * pairs, nbytes=nbytes)
    print(
        f"[{arm_name}] pairs {first_pair}-{first_pair + pairs - 1}: {result.wins}/"
        f"{result.draws}/{result.losses} W/D/L, score={sum(result.pair_scores) / pairs:.3f} "
        f"in {elapsed:.0f}s"
    )


def play_assigned(ctx: WorkerContext, stats_rec: WorkerStats, arm: str, first_pair: int):
    """Play an assigned round, then mark its assignment played: marked rather
    than deleted, since the round must stay assigned until the controller has
    it (match_eval/dispatch.py)."""
    play_round(ctx, stats_rec, arm, first_pair)
    inbox = ctx.tag_paths().match_inbox_dir(ctx.worker_id)
    token = inbox / ASSIGNED_DIR / assignment_name(arm, first_pair)
    token.rename(token.with_name(token.name + DONE_SUFFIX))


def run(ctx: WorkerContext) -> int:
    """The match_arms role entry point."""
    inbox = ctx.tag_paths().match_inbox_dir(ctx.worker_id)
    stats_rec = WorkerStats(ctx)
    print(f"worker {ctx.worker_id}: playing assigned arms rounds vs '{ctx.params.opponent}'")
    cycles = 0
    try:
        while ctx.max_cycles == 0 or cycles < ctx.max_cycles:
            assigned = assigned_round(inbox)
            if assigned is None:
                time.sleep(POLL_SECONDS)
                continue
            cycles += 1
            play_assigned(ctx, stats_rec, *assigned)
    except WorkerStopped:
        print("SIGTERM: exiting (the round in play is discarded and replayed on next start)")
    return 0
