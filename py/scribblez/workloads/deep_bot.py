"""The deep_bot workload: DeepBot's generations (docs/plans/deep_bot.md,
"Continuous training"). A tag starts from a leave inference model and a leaf
network (its seeds), plays DeepBot on them against itself, and trains both
models on those games, warm-started from the seeds.

The trainer publishes each generation's models as the next release, and the
generators play the newest release they hold, picking up a new one at their
next chunk, so the policy improves with the models. Creating the tag copies
its seeds under it (`finalize`): either a previous tag of this workload
(`seed_tag`), whose rolling checkpoint holds both models, or a
leave_inference and a deep_bot_leaf_eval tag.

Self-play and the matches play one policy, the params' DeepBot: by default the
greedy player, which values every legal move once with the leaf in belief
mode. Each chunk carries the .forgone sidecars the leave inference rows read
and the .belief sidecars the leaf's belief-mode rows read, both written by the
generator under the release that played the chunk, so a row reads the belief
its own release acted on.

In self-play, `label_probability` of DeepBot's turns are labeled turns: it
searches them (engine sim/labeled_turn_search.h), plays the search's best, and
the chunk's .labels sidecar files the search (engine data/label_log.h). The
leaf trains `leaf_rows_per_labeled_turn` of each labeled turn's searched rows
beside its game rows, their value targets the search's. The matches measure
the release's own player, which labels nothing.

The greedy player values every legal move, so each of its turns also makes a
prefilter record, which the chunk's .prefilter sidecar files and the trainer
summarizes, keeping the chunks with misses (deep_bot/prefilter.py).

The singleton trainer (scribblez/deep_bot/trainer.py) hosts the
data home, scores each generation under its newest release and release 0,
trains both models on it, and publishes them together as the next release
(deep_bot/release.py).

The measure role's slots, any number of them, play each due release as
DeepBot against HastyBot and against release 0, and analyze the known
positions under it for the Positions tab, one match to a slot at a time
(scribblez/deep_bot/measure_dispatch.py). The backfill role adds
the positions the manifest gains later to the analyses already made
(workloads/positions_backfill.py).

Every role but the backfill runs on the controller's machine or on one
reached over ssh.
"""

import functools
from dataclasses import dataclass
from pathlib import Path

from cloud.runtime_abi import RUNTIME_TORCH

from scribblez import params as params_mod
from scribblez.deep_bot import KINDS, LAYOUT, LEAF, LEAVE, WORKLOAD, prefilter, release, seeds
from scribblez.deep_bot_leaf_eval import beliefs
from scribblez.deep_bot_leaf_eval import positions as leaf_positions
from scribblez.generational import lifecycle
from scribblez.generational.scheduler import TICK_FOR_TASK
from scribblez.leave_inference import forgone
from scribblez.params import ParamsError, param
from scribblez.paths import MATCH_RESULTS_DIR, TagPaths
from scribblez.workloads import known_position_inputs, positions_backfill
from scribblez.workloads.base import (
    DeliveredSet,
    RoleSpec,
    StatsSpec,
    WorkerContext,
    WorkloadSpec,
    await_push,
)
from scribblez.workloads.selfplay_gen import (
    GAMES_PER_CHUNK,
    GENERATOR_STATS,
    STAGING_DIR,
    Cycle,
    generate_cycles,
)

# The sidecars every chunk carries (write_chunk_sidecars).
CHUNK_SIDECARS = (forgone.SUFFIX, beliefs.SUFFIX)
# The sidecars a chunk carries where its games made what they hold, which the
# .slog writer files beside the .slog: the searches of labeled turns (engine
# data/label_log.h) and the greedy turns' prefilter records (engine
# data/prefilter_log.h).
LABELS_SUFFIX = ".labels"
OPTIONAL_CHUNK_SIDECARS = (LABELS_SUFFIX, prefilter.SUFFIX)


@dataclass(frozen=True)
class DeepBotParams:
    # The seeds.
    seed_tag: str = param(
        "",
        "deep_bot tag whose rolling checkpoint seeds both models: the previous "
        "generation. Empty: seed from seed_leave_tag and seed_leaf_tag",
    )
    seed_leave_tag: str = param(
        "", "leave_inference tag the leave inference model starts from, when seed_tag is empty"
    )
    seed_leaf_tag: str = param(
        "", "deep_bot_leaf_eval tag the leaf network starts from, when seed_tag is empty"
    )
    # The policy: DeepBot on the newest release, in both seats of self-play
    # and as the matches' player.
    candidates: int = param(
        0, "DeepBot's candidates: HastyBot's best by static equity; 0 = every legal move"
    )
    belief_mode: bool = param(
        True,
        "value each candidate once with the leaf reading the opponent's leave as the belief; "
        "False: over opp_leaves leaves drawn from it",
    )
    opp_leaves: int = param(
        16, "the opponent's leaves DeepBot values each candidate over outside belief mode"
    )
    # Labeled turns (docs/plans/deep_bot.md, "A labeled turn's search"), in
    # self-play only. About 1/22 is one labeled turn a game.
    label_probability: float = param(
        0.045, "the share of self-play turns DeepBot searches to label, in belief mode; 0 = none"
    )
    search_candidates: int = param(50, "a labeled turn's search: the greedy turn's best moves")
    search_deals: int = param(16, "a labeled turn's search: the most deals a candidate gets")
    search_first_deals: int = param(
        4, "a labeled turn's search: every candidate's deals before the race's first look"
    )
    search_plies: int = param(2, "a labeled turn's search: greedy plies before the cutoff")
    search_ply_moves: int = param(
        50, "a labeled turn's search: static equity's best moves a ply's mover values"
    )
    search_race_sigmas: float = param(
        3.0, "a labeled turn's search: standard errors below the leader that stop a candidate"
    )
    # Self-play. Greedy self-play plays ~4.5 games a second on one machine, and
    # about 1.2 at one labeled turn a game: a generation is ~70 minutes.
    games_per_generation: int = param(5000, "self-play games per generation")
    games_per_chunk: int = param(
        200, "games per generator chunk: how soon a generator picks up a new release"
    )
    open_ahead: int = param(
        2, "generations kept open ahead of the trainer's cursor before generators are parked"
    )
    # Training windows, in generations ending at the cursor. 4 x 5 trains each
    # turn of a game about once, as the standalone workloads' recipes do.
    leave_window: int = param(4, "generations the leave inference model trains over")
    leave_turns_per_game: int = param(
        5, "leave inference: turns trained per game per generation; 0 = every eligible turn"
    )
    leaf_window: int = param(4, "generations the leaf network trains over")
    leaf_turns_per_game: int = param(
        5, "leaf network: turns trained per game per generation; 0 = every eligible turn"
    )
    leaf_belief_fraction: float = param(
        0.5, "the share of the leaf's rows that read the belief rather than the true leave"
    )
    leaf_rows_per_labeled_turn: int = param(
        16,
        "leaf network: searched rows trained per labeled turn per generation, besides the game "
        "rows; each a candidate's belief-mode row at leaf_belief_fraction, else a deal's",
    )
    leaf_result_mix: float = param(
        0.25, "leaf network: the game result's share of the played move's searched target"
    )
    # The prefilter research (deep_bot/prefilter.py).
    prefilter_keep_k: int = param(
        10,
        "keep every chunk with a turn whose best is outside static equity's top K, for the "
        "prefilter research (data/prefilter_misses/, never evicted)",
    )
    # The rows-clocks, in generations of this workload's rows. At the defaults
    # a generation is ~100K rows a model: the warmup the standalone recipes'
    # 200K rows, the average 5M.
    warmup_generations: int = param(2, "linear LR warmup length, in generations")
    averaging_generations: int = param(
        50, "schedule_free: the deployed average covers at most the last this many generations"
    )
    leave_lr: float = param(0.0, "leave inference learning rate; 0 = its optimizer arm's default")
    leaf_lr: float = param(0.0, "leaf network learning rate; 0 = its optimizer arm's default")
    # The measure role's matches and analyses.
    match_every_generations: int = param(
        10, "measure every Nth release: matches against HastyBot and release 0; 0 = none"
    )
    match_games: int = param(
        1000, "games of each match, mirrored in pairs over the same seeds for every release"
    )
    match_seed: int = param(1, "the matches' first game seed (not 0)")
    analysis_opp_leaves: int = param(
        128, "the opponent's leaves the Positions tab's analysis values each move over"
    )
    analysis_search_deals: int = param(
        64,
        "the most deals a candidate gets in the Positions tab's labeled-turn search, the "
        "search_* settings' otherwise; 0 = no search",
    )
    max_generations: int = param(
        -1, "stop the trainer after this many generations (-1 = run until paused)", end=True
    )

    def __post_init__(self):
        if self.seed_tag and (self.seed_leave_tag or self.seed_leaf_tag):
            raise ParamsError("give seed_tag or seed_leave_tag and seed_leaf_tag, not both")
        for name in ("leave_window", "leaf_window"):
            if getattr(self, name) < 1:
                raise ParamsError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.match_games < 2 or self.match_games % 2:
            raise ParamsError(f"match_games must be even and >= 2, got {self.match_games}")
        if self.match_seed == 0:
            raise ParamsError("match_seed must not be 0, which play_game reads as a random seed")
        if self.candidates < 0:
            raise ParamsError(f"candidates must be >= 0, got {self.candidates}")
        if not 0 < self.games_per_chunk <= GAMES_PER_CHUNK:
            raise ParamsError(
                f"games_per_chunk must be in 1..{GAMES_PER_CHUNK}, got {self.games_per_chunk}"
            )
        for name in ("leaf_belief_fraction", "leaf_result_mix", "label_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ParamsError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if self.label_probability > 0 and not self.belief_mode:
            raise ParamsError("label_probability needs belief_mode")
        if not 1 <= self.search_first_deals <= self.search_deals:
            raise ParamsError("need 1 <= search_first_deals <= search_deals")
        for name in ("search_candidates", "search_ply_moves"):
            if getattr(self, name) < 1:
                raise ParamsError(f"{name} must be >= 1, got {getattr(self, name)}")
        if 0 < self.analysis_search_deals < self.search_first_deals:
            raise ParamsError("analysis_search_deals must be 0 or >= search_first_deals")
        if self.search_plies < 0 or self.leaf_rows_per_labeled_turn < 0:
            raise ParamsError("search_plies and leaf_rows_per_labeled_turn must be >= 0")

    @property
    def window(self) -> int:
        """The generations behind the cursor the tag keeps: the longer of the
        models' windows. The controller reads it for its copy of a remote
        trainer's generations."""
        return max(self.leave_window, self.leaf_window)


def label_options(params) -> str:
    """DeepBot's options for the params' labeled turns."""
    return (
        f" --label-probability={params.label_probability}"
        f" --search-candidates={params.search_candidates} --search-deals={params.search_deals}"
        f" --first-deals={params.search_first_deals} --search-plies={params.search_plies}"
        f" --ply-moves={params.search_ply_moves} --race-sigmas={params.search_race_sigmas}"
    )


def deepbot_spec(leaf: Path, leave: Path, params, labels: bool = False) -> str:
    """The --player spec of the params' DeepBot, endgame solved, on a
    release's leaf network and leave inference model, labeling turns with
    `labels` (self-play)."""
    spec = (
        f"--type=deepbot-endgame --leaf-model={leaf} --leave-inference={leave} "
        f"--candidates={params.candidates} --opp-leaves={params.opp_leaves}"
    )
    if params.belief_mode:
        spec += " --belief-mode"
    if labels and params.label_probability > 0:
        spec += label_options(params)
    return spec


def release_spec(root: Path, number: int, params, labels: bool = False) -> str:
    """DeepBot on release `number` of the releases laid out under `root`: a
    tag's, or a measure slot's inbox; labeling turns with `labels`."""
    leaf, leave = (root / release.export_rel(number, kind) for kind in (LEAF, LEAVE))
    return deepbot_spec(leaf, leave, params, labels)


def newest_release(ctx: WorkerContext) -> int:
    """The newest release the worker holds. The trainer publishes release 0
    before its data home's first heartbeat releases the generators, so a
    local generator that finds none raises FileNotFoundError. A remote one
    may have started before the controller's first push and waits for it
    (await_push)."""
    paths = ctx.tag_paths()
    why = f"no release under {release.releases_dir(paths)}; start the trainer"
    return await_push(ctx, functools.partial(release.newest, paths), why)


def write_chunk_sidecars(leave: Path, chunk_dir: Path, threads: int):
    """A chunk's sidecars: the .forgone the leave inference rows and the
    belief tool read, then the .belief under the leave inference model
    `leave`, the one the chunk's release played with."""
    forgone.write_sidecars(chunk_dir, threads)
    beliefs.write_sidecars(chunk_dir, leave, threads)


def release_cycle(ctx: WorkerContext) -> Cycle:
    """A cycle on the newest release the worker holds."""
    paths = ctx.tag_paths()
    number = newest_release(ctx)
    print(f"playing release {number}")
    leave = release.export_path(paths, number, LEAVE)
    return Cycle(
        release_spec(paths.root, number, ctx.params, labels=True),
        functools.partial(write_chunk_sidecars, leave),
    )


def run_generate(ctx: WorkerContext) -> int:
    """Hidden-leaves DeepBot self-play on the newest release, without random
    openings, each chunk with its .forgone and .belief sidecars and its
    .labels where it labeled a turn."""
    return generate_cycles(
        ctx,
        functools.partial(release_cycle, ctx),
        CHUNK_SIDECARS,
        face_up_leaves=False,
        random_opening_mean=0.0,
        games_per_chunk=ctx.params.games_per_chunk,
        optional_suffixes=OPTIONAL_CHUNK_SIDECARS,
    )


def release_files(paths: TagPaths, params) -> list[str]:
    """The generate role's RoleSpec.tag_files: the newest release's files."""
    return LAYOUT.newest_files(paths)


def seed_files(paths: TagPaths, params) -> list[str]:
    """The train role's RoleSpec.tag_files: the two seeds."""
    return seeds.files(paths, KINDS)


def seed_sources(params, mount_root: Path) -> dict[str, Path]:
    """Each model's seed: the previous generation's rolling checkpoint, which
    holds both, or the standalone tags'. Raises ParamsError if a tag is
    missing or has no checkpoint."""
    if params.seed_tag:
        return dict.fromkeys(KINDS, seeds.checkpoint_of(params.seed_tag, WORKLOAD, mount_root))
    return {kind: seeds.source(params, kind, mount_root) for kind in KINDS}


def finalize(spec, paths: TagPaths, params: DeepBotParams) -> DeepBotParams:
    """Copy the seeds under the new tag, failing here, where the operator
    sees it and before anything is copied, if a seed is missing."""
    seeds.install(paths, seed_sources(params, paths.mount_root))
    return params


def backfill_exports(paths: TagPaths, params, number: int) -> tuple[Path, Path]:
    """The positions_backfill.Exports of release `number`: its leaf network and leave
    inference model, which its analysis drew the opponent's leaves from."""
    return release.export_path(paths, number, LEAF), release.export_path(paths, number, LEAVE)


def complete(spec, paths: TagPaths, params) -> bool:
    """The WorkloadSpec.complete entry: whether the trainer's published
    cursor has reached `max_generations`."""
    generation = lifecycle.read_train_state(paths).get("generation_index", 0)
    return params_mod.reached(generation, params.max_generations)


def progress(spec, paths: TagPaths, params) -> list[tuple[str, object]]:
    """The newest release and the games it has trained on."""
    out: list[tuple[str, object]] = []
    newest = release.newest(paths)
    if newest is not None:
        out.append(("release", newest))
    state = lifecycle.read_train_state(paths)
    if state:
        out.append(("games trained on", state.get("rows_trained", 0)))
    return out


def belief_model(paths: TagPaths, params, generation: int) -> tuple[Path, str]:
    """The leave inference model the Positions tab charts the opponent's rack
    under at `generation`, and its label: the release of that number, whose
    analysis the tab shows and which played the generation's self-play."""
    return release.export_path(paths, generation, LEAVE), f"release {generation}"


def run_backfill(ctx: WorkerContext) -> int:
    return positions_backfill.run(ctx, backfill_exports)


def inputs(params, mount_root: Path) -> dict[str, Path]:
    """The measure role's out-of-tag inputs: the known positions."""
    return known_position_inputs.inputs()


SPEC = WorkloadSpec(
    name=WORKLOAD,
    title="Advance DeepBot a generation",
    params_cls=DeepBotParams,
    roles=(
        RoleSpec(
            name="generate",
            title="Generator (GPU)",
            background=True,
            runner="scribblez.workloads.deep_bot:run_generate",
            tag_files="scribblez.workloads.deep_bot:release_files",
            gpu=True,
            stats=GENERATOR_STATS,
        ),
        RoleSpec(
            name="train",
            title="Trainer (GPU)",
            runner="scribblez.deep_bot.trainer:run",
            runtime=RUNTIME_TORCH,
            ingest="scribblez.generational.train_ingest:tick",
            singleton=True,
            tag_files="scribblez.workloads.deep_bot:seed_files",
            delivered_sets=(
                DeliveredSet(
                    outbox=release.OUTBOX,
                    marker=release.MANIFEST,
                    install="scribblez.deep_bot.release:install",
                ),
            ),
            gpu=True,
            stats=StatsSpec(
                unit="games",
                phases={"eval_s": "eval", "train_s": "train", "upload_s": "upload"},
                background=frozenset({"upload_s"}),  # the trainer's OutputDeliverer thread
            ),
        ),
        RoleSpec(
            name="measure",
            title="Matches (GPU)",
            background=True,
            runner="scribblez.deep_bot.measure:run",
            dispatch="scribblez.deep_bot.measure_dispatch:tick",
            inputs="scribblez.workloads.deep_bot:inputs",
            gpu=True,
            stats=StatsSpec(
                unit="games", phases={"match_s": "match", "positions_s": "known positions"}
            ),
        ),
        RoleSpec(
            name=positions_backfill.ROLE,
            title="Positions backfill (GPU)",
            background=True,
            runner="scribblez.workloads.deep_bot:run_backfill",
            singleton=True,
            kinds=("local",),
            gpu=True,
            stats=positions_backfill.STATS,
        ),
    ),
    scheduler=TICK_FOR_TASK,
    progress="scribblez.workloads.deep_bot:progress",
    complete="scribblez.workloads.deep_bot:complete",
    finalize="scribblez.workloads.deep_bot:finalize",
    pace_role="train",
    collected_dirs=(
        STAGING_DIR,
        MATCH_RESULTS_DIR,
        leaf_positions.POSITIONS_DIR,
        prefilter.MISSES_DIR,
    ),
    primary_params=(
        "seed_tag",
        "seed_leave_tag",
        "seed_leaf_tag",
        "games_per_generation",
        "candidates",
        "belief_mode",
        "label_probability",
    ),
)
