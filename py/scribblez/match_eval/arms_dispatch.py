"""Controller-side match_arms: spreading an experiment's rounds over its arms
slots and recording what they deliver (the RoleSpec.dispatch tick; arms.py is
the worker's half).

It follows match eval's exchange (match_eval/dispatch.py): a slot's inbox is
the ledger of its assignments, an assignment stays until its round is
recorded, and recording is idempotent. Each round is an assignment of its own,
so any number of slots share an experiment, and the controller keeps a round
off every slot but the one holding it. A slot holds one unplayed round at a
time and gets the next once it has marked that one played. Rounds go out arm
by arm, in the arms' declared order.

A round is recorded once its games are in the arm's games directory
(TagPaths.arm_games_dir) under the round's name: those files are the
experiment's durable record. Recording a round recomputes the arm's running
tally from its games and adds the round's play time to the tally's, and an arm
whose rounds are all there gets its match_arm row. A round delivered twice (a
paused slot replaying one another slot has since played) keeps its first copy.

A delivery whose record or games cannot be read is quarantined (renamed to
.bad): the round has no games, so it falls due again, and its played
assignment is cleared like a recorded one's.
"""

import json
from pathlib import Path

from scribblez import stats
from scribblez.dashboard import db
from scribblez.match_eval import arms_report
from scribblez.match_eval.arms import ASSIGNED_DIR, assignment_name, parse_assignment, parse_stem
from scribblez.paths import DONE_SUFFIX, MATCH_GAMES_DIR, TagPaths
from scribblez.workloads.match_arms import first_pairs, pairs_in_round, parse_arms

# A round: (arm name, its first pair).
Round = tuple[str, int]


def games_name(first_pair: int) -> str:
    """A recorded round's games file, in its arm's games directory."""
    return f"pairs_{first_pair:06d}.slog"


def recorded(paths: TagPaths, params) -> set[Round]:
    """The rounds whose games are in their arm's games directory."""
    done = set()
    for arm in parse_arms(params.arms):
        held = {p.name for p in paths.arm_games_dir(arm.name).glob("pairs_*.slog")}
        done |= {(arm.name, f) for f in first_pairs(params) if games_name(f) in held}
    return done


def due(params, done: set[Round]) -> list[Round]:
    """The rounds not recorded, arm by arm in declared order."""
    return [
        (arm.name, f)
        for arm in parse_arms(params.arms)
        for f in first_pairs(params)
        if (arm.name, f) not in done
    ]


def tally(games: arms_report.ArmGames, elapsed_s: float) -> dict:
    """An arm's match_arm columns over its games."""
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


# ---- recording ------------------------------------------------------------


def _delivered(paths: TagPaths) -> list[Path]:
    """Delivered rounds' records not yet recorded."""
    return sorted(paths.match_results_dir.glob("*.json"))


def _delivered_games(paths: TagPaths, stem: str) -> Path:
    return paths.data_dir / MATCH_GAMES_DIR / f"{stem}.slog"


def _read_delivery(paths: TagPaths, params, record: Path) -> tuple[Round, float]:
    """The round a delivered record announces and its play time, once its
    games are found to be the round's pairs, every one complete. Raises
    (OSError, ValueError, KeyError, IndexError) if they are not, or if the
    record cannot be read."""
    rnd = parse_stem(record.stem)
    elapsed = float(json.loads(record.read_text())["elapsed_s"])
    games = arms_report.read_games_file(_delivered_games(paths, record.stem))
    pairs = pairs_in_round(params, rnd[1])
    if len(games) != 2 * pairs or len(arms_report.complete_pairs(games)) != pairs:
        raise ValueError(f"{len(games)} games, not the round's {pairs} complete pairs")
    return rnd, elapsed


def _quarantine(path: Path):
    try:
        path.replace(path.with_suffix(".bad"))
    except FileNotFoundError:
        pass


def _write_progress(paths: TagPaths, conn, params, arm: str, elapsed_s: float):
    """The arm's running tally over the games recorded so far."""
    games = arms_report.read_arm_games(paths.arm_games_dir(arm))
    progress = {
        "pairs_done": len(arms_report.complete_pairs(games)),
        "pairs_total": params.pairs_per_arm,
    }
    db.write_match_arm_progress(conn, arm, {**tally(games, elapsed_s), **progress})


def _record(paths: TagPaths, conn, params, rnd: Round, games: Path, elapsed_s: float):
    """Move a delivered round's games under its arm and update the arm's
    running tally, unless the round is already recorded."""
    arm, first_pair = rnd
    dest = paths.arm_games_dir(arm) / games_name(first_pair)
    if dest.exists():
        games.unlink()
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    games.replace(dest)
    prior = db.read_match_arm_progress(conn).get(arm)
    _write_progress(paths, conn, params, arm, (prior["elapsed_s"] if prior else 0.0) + elapsed_s)


def ingest(paths: TagPaths, conn, params) -> list[Round]:
    """Record every delivered round, in name order. Returns the rounds
    newly recorded or found recorded already."""
    rounds = []
    for record in _delivered(paths):
        games = _delivered_games(paths, record.stem)
        try:
            rnd, elapsed_s = _read_delivery(paths, params, record)
        except (OSError, ValueError, KeyError, IndexError) as e:
            print(f"match arms: quarantining unreadable round {record.stem}: {e}")
            _quarantine(record)
            _quarantine(games)
            continue
        _record(paths, conn, params, rnd, games, elapsed_s)
        record.unlink()
        rounds.append(rnd)
    return rounds


def quarantined(paths: TagPaths) -> set[Round]:
    """The rounds whose delivery ingest quarantined. Ingest quarantines any
    record in the directory, so names that do not parse are skipped."""
    found = set()
    for path in paths.match_results_dir.glob("*.bad"):
        try:
            found.add(parse_stem(path.stem))
        except ValueError:
            continue
    return found


def finalize(paths: TagPaths, conn, params, done: set[Round]):
    """Give each arm whose rounds are all recorded its match_arm row, over its
    games and the play time its running tally summed."""
    measured = {r["arm"] for r in db.read_all_match_arms(conn)}
    progress = db.read_match_arm_progress(conn)
    for arm in parse_arms(params.arms):
        if arm.name in measured or any((arm.name, f) not in done for f in first_pairs(params)):
            continue
        games = arms_report.read_arm_games(paths.arm_games_dir(arm.name))
        elapsed_s = progress[arm.name]["elapsed_s"] if arm.name in progress else 0.0
        record = {"player_spec": arm.player_spec, "opponent": params.opponent}
        db.write_match_arm(conn, arm.name, {**tally(games, elapsed_s), **record})


# ---- assigning ------------------------------------------------------------


def _inbox(paths: TagPaths, slot) -> str:
    """The slot's assignments directory, relative to the tag root."""
    return f"{paths.match_inbox_dir(slot.worker_id).relative_to(paths.root)}/{ASSIGNED_DIR}"


def _held(paths: TagPaths, slot, settled: set[Round]) -> list[str]:
    """The slot's assignments, played or not, after removing the played ones
    whose round is settled (recorded or quarantined)."""
    inbox = _inbox(paths, slot)
    left = []
    for name in slot.list(inbox):
        if name.endswith(DONE_SUFFIX) and parse_assignment(name) in settled:
            slot.remove(f"{inbox}/{name}")
        else:
            left.append(name)
    return left


def assign(paths: TagPaths, slots, pending: list[Round], settled: set[Round]):
    """Give each idle slot, one holding no unplayed assignment, the first
    pending round no slot holds. Lists every slot's inbox, a round trip each
    to a remote slot."""
    held = {slot.worker_id: _held(paths, slot, settled) for slot in slots}
    taken = {parse_assignment(name) for names in held.values() for name in names}
    free = [rnd for rnd in pending if rnd not in taken]
    for slot in slots:
        if not free:
            return
        if all(name.endswith(DONE_SUFFIX) for name in held[slot.worker_id]):
            arm, first_pair = free.pop(0)
            text = json.dumps({"arm": arm, "first_pair": first_pair}) + "\n"
            slot.write_text(f"{_inbox(paths, slot)}/{assignment_name(arm, first_pair)}", text)


def tick(spec, paths: TagPaths, params, slots) -> bool:
    """One controller-side pass for one task (the RoleSpec.dispatch hook).
    Returns whether a round is still owed: unassigned, in play, or on its way
    here. The cheap filesystem checks come before opening the database, as in
    match eval's tick."""
    if not slots and not _delivered(paths):
        return True  # nothing to assign or record; not worth opening the database
    conn = db.connect(paths.dashboard_db)
    try:
        ingest(paths, conn, params)
        done = recorded(paths, params)
        finalize(paths, conn, params, done)
        pending = due(params, done)
        if pending:
            assign(paths, slots, pending, done | quarantined(paths))
        return bool(pending)
    finally:
        conn.close()
