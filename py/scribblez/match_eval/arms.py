"""The match_arms role runner: plays a list of agent configurations ("arms")
against one opponent, one arm per cycle.

Each cycle takes the first arm without a match_arm row and plays the rest of
its pair budget through the match harness, a round of round_pairs pairs at a
time, then writes the row the dashboard's Arms tab reads. Every arm starts
from the same base seed and plays the same rounds, so all arms face the same
deals pair for pair (common random numbers) and their scores compare directly.

An arm's saved games (TagPaths.arm_games_dir, .slog files) are its durable
record: a round's games land there only once the round is complete, and the
arm's tally is computed from them. A stop mid-arm loses only the round in
play, and the next start resumes at the first round the directory lacks.
After every round the runner also writes the arm's running tally
(match_arm_progress), for the dashboard, and a stats record, from which the
Stats tab and the tag listing's pace read the rate of play.

Once every arm has a row the runner exits; when the dashboard respawns it, it
finds nothing to do and exits again.
"""

import shutil
import time
from pathlib import Path

from scribblez import stats
from scribblez.dashboard import db
from scribblez.match_eval import arms_report, harness
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.match_arms import Arm, parse_arms
from scribblez.workloads.worker import WorkerFatal, WorkerStats, WorkerStopped


def _pending_arm(conn, arms: list[Arm]) -> Arm | None:
    """The first arm with no row, in the experiment's declared order."""
    done = {r["arm"] for r in db.read_all_match_arms(conn)}
    for arm in arms:
        if arm.name not in done:
            return arm
    return None


def _saved_pairs(games: arms_report.ArmGames, round_pairs: int, pairs_total: int) -> int:
    """The pairs an arm's saved games complete. Raises WorkerFatal unless they
    are whole rounds of complete pairs, the only state the runner leaves: a
    resume from anything else would deal the arm different games from the
    other arms'."""
    pairs = len(arms_report.complete_pairs(games))
    if len(games) != 2 * pairs or (pairs % round_pairs and pairs != pairs_total):
        raise WorkerFatal(
            f"saved games are {len(games)} games in {pairs} complete pairs, not whole "
            f"rounds of {round_pairs} pairs: cannot resume the arm on the same deals"
        )
    return pairs


def _tally(games: arms_report.ArmGames, elapsed_s: float) -> dict:
    """An arm's match_arm columns over its saved games."""
    seeds = arms_report.complete_pairs(games)
    counts = stats.pair_score_counts(list(arms_report.pair_means(games, seeds, "result")))
    results = [g.result for g in games.values()]
    mean, ci = stats.score_confidence_interval(counts)
    return {
        "games": len(results),
        "wins": results.count(1.0),
        "draws": results.count(0.5),
        "losses": results.count(0.0),
        "pair_counts": counts,
        "score": mean,
        "ci_half_width": ci,
        "elapsed_s": elapsed_s,
    }


def _prior_elapsed(conn, arm: Arm, pairs_done: int) -> float:
    """The wall time an arm's saved rounds took, from its running tally. A
    tally behind the saved games (a stop between a round landing and its tally
    being written) undercounts that round; a missing one counts nothing."""
    tally = db.read_match_arm_progress(conn).get(arm.name)
    return tally["elapsed_s"] if tally and tally["pairs_done"] <= pairs_done else 0.0


def _land(staging: Path, games_dir: Path):
    """Move a finished round's .slog files into the arm's games directory."""
    games_dir.mkdir(parents=True, exist_ok=True)
    for path in staging.glob("*.slog"):
        path.rename(games_dir / path.name)


def _play_arm(ctx: WorkerContext, conn, stats_rec: WorkerStats, arm: Arm) -> dict:
    """Play the rounds of an arm its saved games lack, recording its running
    tally and a stats record after each; returns its match_arm record."""
    p = ctx.params
    work = ctx.tag_paths().work_dir(ctx.worker_id)
    staging = work / "round_games"
    games_dir = ctx.tag_paths().arm_games_dir(arm.name)
    games = arms_report.read_arm_games(games_dir) if games_dir.is_dir() else {}
    pairs_done = _saved_pairs(games, p.round_pairs, p.pairs_per_arm)
    elapsed = _prior_elapsed(conn, arm, pairs_done)
    if pairs_done:
        print(f"[{arm.name}] resuming at {pairs_done}/{p.pairs_per_arm} pairs")
    while pairs_done < p.pairs_per_arm:
        num_pairs = min(p.round_pairs, p.pairs_per_arm - pairs_done)
        shutil.rmtree(staging, ignore_errors=True)  # a stopped round's
        t0 = time.monotonic()
        harness.play_round(
            arm.player_spec,
            p.opponent,
            num_pairs=num_pairs,
            threads=ctx.threads,
            seed=p.seed + pairs_done,
            results_file=work / "match_results.jsonl",
            face_up_leaves=p.face_up_leaves,
            slog_dir=staging,
        )
        _land(staging, games_dir)
        round_s = time.monotonic() - t0
        elapsed += round_s
        pairs_done += num_pairs
        games = arms_report.read_arm_games(games_dir)
        tally = _tally(games, elapsed)
        progress = {"pairs_done": pairs_done, "pairs_total": p.pairs_per_arm}
        db.write_match_arm_progress(conn, arm.name, {**tally, **progress})
        stats_rec.cycle_done({"match_s": round_s}, units=2 * num_pairs, nbytes=0)
        print(f"[{arm.name}] {pairs_done}/{p.pairs_per_arm} pairs: score={tally['score']:.3f}")
    return {
        **_tally(games, elapsed),
        "player_spec": arm.player_spec,
        "opponent": p.opponent,
    }


def run(ctx: WorkerContext) -> int:
    """The match_arms role entry point."""
    arms = parse_arms(ctx.params.arms)
    conn = db.connect(ctx.tag_paths().dashboard_db)
    stats_rec = WorkerStats(ctx)
    print(f"worker {ctx.worker_id}: {len(arms)} arm(s) vs '{ctx.params.opponent}'")

    cycles = 0
    try:
        while ctx.max_cycles == 0 or cycles < ctx.max_cycles:
            arm = _pending_arm(conn, arms)
            if arm is None:
                print("all arms measured; exiting")
                break
            cycles += 1
            record = _play_arm(ctx, conn, stats_rec, arm)
            db.write_match_arm(conn, arm.name, record)
            print(
                f"[{arm.name}] done: {record['wins']}/{record['draws']}/{record['losses']} "
                f"W/D/L, score={record['score']:.3f}+-{record['ci_half_width']:.3f} "
                f"in {record['elapsed_s']:.0f}s"
            )
    except WorkerStopped:
        print("SIGTERM: exiting (the round in play is discarded and replayed on next start)")
    return 0
