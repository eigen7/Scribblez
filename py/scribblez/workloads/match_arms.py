"""The match-arms workload: several named agent configurations ("arms"), each
played against one fixed opponent under the shared match discipline
(docs/evaluation_plan.md).

A tag is one experiment. Its frozen params name the arms (player-0 specs), the
opponent, and the pair budget. Every arm uses the same base seed, so the
engine's --paired mode gives common random numbers across arms: each faces
identical deals, and per-arm scores differ only by what the arms do with them.
A parameter sweep of one agent and a comparison of agents against baselines
are both just arm lists.

An arm's pairs are played in rounds of round_pairs, each from a seed of its
own, so any number of arms slots, local or on other machines, share one
experiment: the controller hands each idle slot the next round that no slot
holds, arm by arm in declared order, and records what the slots deliver in the
tag's dashboard.db (match_eval/arms_dispatch.py; match_eval/arms.py plays a
round). Once every arm is measured the dashboard finishes the role.
"""

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from scribblez.dashboard import db
from scribblez.params import ParamsError, param
from scribblez.paths import MATCH_GAMES_DIR, MATCH_RESULTS_DIR, TagPaths
from scribblez.workloads.base import (
    RoleSpec,
    SlotPlan,
    StatsSpec,
    WorkerContext,
    WorkloadSpec,
    resolve_input,
)

# An arm's name names its files (TagPaths.arm_games_dir, a round's
# assignment), so it keeps to characters every filesystem and the collection's
# listing take as they are.
_ARM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# The most pairs a round may hold: play_game writes its games into .slog files
# of 1000 games each (kGamesPerFile, engine/src/arena/game_runner.cpp), and a
# round is delivered as one.
MAX_ROUND_PAIRS = 500

# Where a remote slot finds the files the player specs name, under its tag
# root: each at its absolute path below this directory.
INPUT_DIR = "inputs/player-files"


@dataclass(frozen=True)
class Arm:
    """One named player-0 configuration of the experiment."""

    name: str
    player_spec: str


def parse_arms(text: str) -> list[Arm]:
    """Parse the `arms` param: semicolon-separated `name=<player spec>` entries,
    each split on its first '=' only, since player specs contain '=' themselves
    (e.g. "k5=--type=neural-sim --sim-top-k=5").

    Raises ParamsError on a malformed entry or a duplicate or empty name, so a
    bad string fails task creation instead of wedging the tag's runner. An
    empty string is a valid experiment with nothing to measure: the params
    dataclass must be constructible from its defaults.
    """
    arms: list[Arm] = []
    errors: list[str] = []
    entries = [e.strip() for e in text.split(";") if e.strip()]
    for entry in entries:
        name, eq, spec = entry.partition("=")
        name, spec = name.strip(), spec.strip()
        if not eq or not name or not spec:
            errors.append(f"arms: expected 'name=<player spec>', got '{entry}'")
        elif name.startswith("-"):
            # "--type=greedy" would parse as name "--type": almost certainly a
            # forgotten name, so refuse rather than record a nonsense arm.
            errors.append(f"arms: name '{name}' looks like a spec token -- missing 'name='?")
        elif not _ARM_NAME.fullmatch(name):
            errors.append(
                f"arms: name '{name}' must start with a letter or digit and hold only "
                "letters, digits, '.', '_' and '-'"
            )
        elif any(a.name == name for a in arms):
            errors.append(f"arms: duplicate arm name '{name}'")
        else:
            arms.append(Arm(name, spec))
    if errors:
        raise ParamsError(*errors)
    return arms


@dataclass(frozen=True)
class MatchArmsParams:
    arms: str = param(
        "",
        "semicolon-separated 'name=<player spec>' arms (player 0), each spec split from its "
        "name at the first '='; e.g. 'k5=--type=neural-sim --model=m.onnx --sim-top-k=5; "
        "k10=--type=neural-sim --model=m.onnx'",
    )
    opponent: str = param("--type=sim", "the fixed opponent's --player spec, shared by every arm")
    pairs_per_arm: int = param(200, "mirrored game pairs played per arm")
    round_pairs: int = param(
        25,
        "pairs per round, the unit of work a slot is handed: the granularity of progress, "
        f"and the most a SIGTERM loses (at most {MAX_ROUND_PAIRS})",
    )
    seed: int = param(
        1,
        "base game seed, shared across arms so every arm faces identical deals (must be nonzero)",
    )
    face_up_leaves: bool = param(True, "play the face-up-leaves variant (docs/roadmap.md)")

    # Runs wherever params are created (task creation, CLI, worker env), so a
    # bad experiment definition never reaches a runner.
    def __post_init__(self):
        parse_arms(self.arms)
        if self.seed == 0:
            raise ParamsError("seed must be nonzero (0 asks play_game for entropy, unfixing deals)")
        if self.pairs_per_arm < 1:
            raise ParamsError("pairs_per_arm must be >= 1")
        if not 1 <= self.round_pairs <= MAX_ROUND_PAIRS:
            raise ParamsError(f"round_pairs must be in [1, {MAX_ROUND_PAIRS}]")


def first_pairs(params) -> range:
    """The first pair of each of an arm's rounds. A round plays from
    seed + its first pair, so every arm's round faces the same deals."""
    return range(0, params.pairs_per_arm, params.round_pairs)


def pairs_in_round(params, first_pair: int) -> int:
    """The pairs in the round from `first_pair`: round_pairs, less in an arm's
    last round when round_pairs does not divide pairs_per_arm."""
    return min(params.round_pairs, params.pairs_per_arm - first_pair)


def player_specs(params) -> list[str]:
    """Every --player spec the experiment plays: the arms', then the opponent's."""
    return [a.player_spec for a in parse_arms(params.arms)] + [params.opponent]


def _named_path(token: str) -> str | None:
    """The absolute path a spec token names, as `--flag=<path>` or as a bare
    `<path>` (a flag's separate value), or None."""
    value = token.partition("=")[2] if token.startswith("-") else token
    return value if value.startswith("/") else None


def _input_rel(path: str) -> str:
    return f"{INPUT_DIR}/{path.lstrip('/')}"


def inputs(params, mount_root: Path) -> dict[str, Path]:
    """The arms role's out-of-tag inputs (RoleSpec.inputs): every file a player
    spec names by absolute path, such as another tag's model export. Only
    named files travel, so a model whose weights sit in an external-data file
    beside it plays only on the controller's machine."""
    return {
        _input_rel(path): Path(path)
        for spec in player_specs(params)
        for token in shlex.split(spec)
        if (path := _named_path(token)) is not None
    }


def localized(ctx: WorkerContext, spec: str) -> str:
    """`spec` with each file it names by absolute path replaced by where this
    slot reads it (resolve_input): the file itself on the controller's machine,
    the staged copy in a remote container. play_game splits a spec as a Unix
    shell would (po::split_unix), so the tokens are rejoined with shell quoting."""
    return shlex.join(_localized_token(ctx, token) for token in shlex.split(spec))


def _localized_token(ctx: WorkerContext, token: str) -> str:
    path = _named_path(token)
    if path is None:
        return token
    local = resolve_input(ctx, _input_rel(path), Path(path))
    return token.removesuffix(path) + str(local)


def _arms_state(paths: TagPaths, params) -> tuple[int, int, list[dict]]:
    """(arms measured, arms total, running tallies of arms not measured), read
    the same way the runner decides what is left."""
    total = len(parse_arms(params.arms))
    if not paths.dashboard_db.is_file():
        return 0, total, []
    conn = db.connect(paths.dashboard_db)
    done = {r["arm"] for r in db.read_all_match_arms(conn)}
    playing = [t for arm, t in db.read_match_arm_progress(conn).items() if arm not in done]
    return len(done), total, playing


def progress(spec: WorkloadSpec, paths: TagPaths, params) -> list[tuple[str, object]]:
    done, total, playing = _arms_state(paths, params)
    rows: list[tuple[str, object]] = [("arms", f"{done}/{total} measured")]
    for t in playing:
        rows.append(
            (
                f"arm {t['arm']}",
                f"{t['pairs_done']}/{t['pairs_total']} pairs, score {t['score']:.3f}",
            )
        )
    return rows


def complete(spec: WorkloadSpec, paths: TagPaths, params) -> bool:
    """The WorkloadSpec.complete entry: whether every arm is measured."""
    done, total, _ = _arms_state(paths, params)
    return done >= total


def layout(params, vcpus: int, generator_threads: int | None) -> list[SlotPlan]:
    """One arms slot on the machine's default threads. Its GPU need is the
    arms' agents', which their specs decide, so it is unmeasured: queue a tag
    with a memory override. Slots on more machines are added by hand."""
    return [SlotPlan("arms", None, None)]


SPEC = WorkloadSpec(
    name="match_arms",
    title="Match arms (agent comparison)",
    params_cls=MatchArmsParams,
    roles=(
        RoleSpec(
            name="arms",
            title="Arms runner (GPU)",
            runner="scribblez.match_eval.arms:run",
            dispatch="scribblez.match_eval.arms_dispatch:tick",
            inputs="scribblez.workloads.match_arms:inputs",
            gpu=True,
            stats=StatsSpec(unit="games", phases={"match_s": "match play"}),
        ),
    ),
    progress="scribblez.workloads.match_arms:progress",
    complete="scribblez.workloads.match_arms:complete",
    layout="scribblez.workloads.match_arms:layout",
    pace_role="arms",
    collected_dirs=(MATCH_GAMES_DIR, MATCH_RESULTS_DIR),
)
