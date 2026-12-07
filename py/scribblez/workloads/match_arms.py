"""The match-arms workload: several named agent configurations ("arms"), each
played against one fixed opponent under the shared match discipline
(docs/evaluation_plan.md).

A tag is one experiment. Its frozen params name the arms (player-0 specs), the
opponent, and the pair budget. Every arm uses the same base seed, so the
engine's --paired mode gives common random numbers across arms: each faces
identical deals, and per-arm scores differ only by what the arms do with them.
A parameter sweep of one agent and a comparison of agents against baselines
are both just arm lists.

The singleton arms role plays one unmeasured arm per cycle and records its
result in the tag's dashboard.db. A restarted or respawned worker skips the
arms already measured, so once the batch is done a respawn exits at once.
"""

from dataclasses import dataclass

from scribblez.dashboard import db
from scribblez.params import ParamsError, param
from scribblez.paths import TagPaths
from scribblez.workloads.base import RoleSpec, SlotPlan, StatsSpec, WorkloadSpec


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
        "pairs per play_game run: the granularity of progress lines, and the most a SIGTERM loses",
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
        if self.round_pairs < 1:
            raise ParamsError("round_pairs must be >= 1")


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
    """One arms runner on the machine's default threads. Its GPU need is the
    arms' agents', which their specs decide, so it is unmeasured: queue a tag
    with a memory override."""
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
            singleton=True,
            kinds=("local",),
            gpu=True,
            stats=StatsSpec(unit="games", phases={"match_s": "match play"}),
        ),
    ),
    progress="scribblez.workloads.match_arms:progress",
    complete="scribblez.workloads.match_arms:complete",
    layout="scribblez.workloads.match_arms:layout",
    pace_role="arms",
)
