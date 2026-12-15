"""The deep_bot workload: DeepBot's generations (docs/plans/deep_bot.md,
"Continuous training"). A tag starts from a rack inference model and a value
network (its seeds), plays DeepBot on them against itself, and trains both
models on those games, warm-started from the seeds.

The trainer publishes each generation's models as the next release, and the
generators play the newest release they hold, picking up a new one at their
next chunk, so the policy improves with the models. Creating the tag copies
its seeds under it (`finalize`): either a previous tag of this workload
(`seed_tag`), whose rolling checkpoint holds both models, or a
rack_inference and a value_net tag.

Self-play and the matches play one policy, the params' DeepBot: by default the
greedy player, which values static equity's best 50 moves once each with the
value network in belief mode. Self-play opens each game with a random opening
of about `explore_plies_mean` exploratory plies, each drawn among the value
network's best few moves with a temperature, and training rows start at its last ply
(docs/plans/deep_bot_cheap_self_play.md); the matches open without one. Each
chunk carries the .forgone sidecars the rack inference rows read
and the .belief sidecars the value network's belief-mode rows read, both written by the
generator under the release that played the chunk, so a row reads the belief
its own release acted on.

In self-play, `prefilter_probability` of DeepBot's turns are the prefilter
research's test turns, which value every legal move without changing the move
played (docs/plans/deep_bot_cheap_self_play.md, "The prefilter dataset"). The
chunk's .prefilter sidecar files their records, which the trainer summarizes,
and the games whose best was outside `prefilter_keep_k` go, with their
sidecars, to data/prefilter_misses/ (deep_bot/prefilter.py).

Self-play also rates each refill's luck (docs/plans/deep_bot_luck_correction.md)
by the baseline and, where the release holds one, by its draw network, a
third model that starts from the value network and trains beside it; the
chunk's .luck sidecar files both.

The prefilter test turns' valued moves, each with the value network's value
in belief mode, are the labels of a fourth model, the action-value network
(docs/plans/deep_bot_action_values.md): the value network's student, which
values a position's every move in one pass, and which starts from the value
network too. The chunk's .actionvalues sidecar files them.

The singleton trainer (scribblez/deep_bot/trainer.py) hosts the
data home, scores each generation under its newest release and release 0,
trains the four models on it, and publishes them together as the next release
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
from scribblez.deep_bot import (
    DRAW,
    LAYOUT,
    RACK,
    SEEDED,
    VALUE,
    WORKLOAD,
    prefilter,
    release,
    seeds,
)
from scribblez.generational import lifecycle
from scribblez.generational.scheduler import TICK_FOR_TASK
from scribblez.params import ParamsError, param
from scribblez.paths import MATCH_RESULTS_DIR, TagPaths
from scribblez.rack_inference import forgone
from scribblez.value_net import beliefs
from scribblez.value_net import positions as value_positions
from scribblez.value_net.wld_loss import CROSS_ENTROPY, LUCK_SOURCES, WLD_LOSSES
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
# .slog writer files beside the .slog: the test turns' prefilter records
# (engine data/prefilter_log.h), the refills' luck (engine data/luck_log.h),
# and the test turns' action-value labels (engine data/action_value_log.h).
LUCK_SUFFIX = ".luck"
ACTION_VALUES_SUFFIX = ".actionvalues"
OPTIONAL_CHUNK_SIDECARS = (prefilter.SUFFIX, LUCK_SUFFIX, ACTION_VALUES_SUFFIX)
# The samples the draw network rates each refill's draw against, beside the
# actual draw: the engine's nn::kDrawRatings - 1 (nn/model_specs.h).
DRAW_SAMPLES = 64


@dataclass(frozen=True)
class DeepBotParams:
    # The seeds.
    seed_tag: str = param(
        "",
        "deep_bot tag whose rolling checkpoint seeds the models: the previous "
        "generation. Empty: seed from seed_rack_tag and seed_value_tag",
    )
    seed_rack_tag: str = param(
        "", "rack_inference tag the rack inference model starts from, when seed_tag is empty"
    )
    seed_value_tag: str = param(
        "", "value_net tag the value network starts from, when seed_tag is empty"
    )
    # The policy: DeepBot on the newest release, in both seats of self-play
    # and as the matches' player.
    candidates: int = param(
        50, "DeepBot's candidates: HastyBot's best by static equity; 0 = every legal move"
    )
    belief_mode: bool = param(
        True,
        "value each candidate once with the value network reading the opponent's leave as "
        "the belief; "
        "False: over opp_leaves leaves drawn from it",
    )
    opp_leaves: int = param(
        16, "the opponent's leaves DeepBot values each candidate over outside belief mode"
    )
    # Exploration (docs/plans/deep_bot_cheap_self_play.md, "Exploration"), in
    # self-play only: the random opening's plies, each DeepBot's exploratory
    # move. Training rows start at the last of them.
    explore_plies_mean: float = param(
        4.0, "self-play's exploratory plies per game: the mean of a rounded exponential"
    )
    explore_moves: int = param(
        5, "an exploratory ply draws among the value network's best this many"
    )
    explore_temperature: float = param(0.02, "an exploratory ply's temperature, in win probability")
    # The Positions tab's labeled-turn search (deep_bot/position_search.py),
    # with `analysis_search_deals` deals.
    search_candidates: int = param(50, "the Positions tab's search: the greedy turn's best moves")
    search_first_deals: int = param(
        4, "the Positions tab's search: every candidate's deals before the race's first look"
    )
    search_plies: int = param(2, "the Positions tab's search: greedy plies before the cutoff")
    search_ply_moves: int = param(
        50, "the Positions tab's search: static equity's best moves a ply's mover values"
    )
    search_race_sigmas: float = param(
        3.0, "the Positions tab's search: standard errors below the leader that stop a candidate"
    )
    # Self-play. At the defaults it plays ~70 games a second on one machine
    # (release 32 of tag v1), the value network about three quarters of that
    # time, so a generation takes about as long as the trainer's ~45 s of training on it.
    games_per_generation: int = param(5000, "self-play games per generation")
    games_per_chunk: int = param(
        200, "games per generator chunk: how soon a generator picks up a new release"
    )
    open_ahead: int = param(
        2, "generations kept open ahead of the trainer's cursor before generators are parked"
    )
    # Training windows, in generations ending at the cursor. 4 x 5 trains each
    # turn of a game about once, as the standalone workloads' recipes do.
    rack_window: int = param(4, "generations the rack inference model trains over")
    rack_turns_per_game: int = param(
        5, "rack inference: turns trained per game per generation; 0 = every eligible turn"
    )
    value_window: int = param(4, "generations the value network trains over")
    value_turns_per_game: int = param(
        5, "value network: turns trained per game per generation; 0 = every eligible turn"
    )
    draw_window: int = param(4, "generations the draw network trains over")
    draw_turns_per_game: int = param(
        5, "draw network: refills trained per game per generation; 0 = every one"
    )
    action_window: int = param(4, "generations the action-value network trains over")
    action_turns_per_game: int = param(
        0, "action-value network: labeled turns trained per game per generation; 0 = every one"
    )
    action_head_layers: int = param(
        1,
        "a new action-value network's head: attention layers over the trunk's tokens; "
        "0 = the factored head. A seed's network keeps its own.",
    )
    value_belief_fraction: float = param(
        0.5,
        "the share of the value network's rows that read the belief rather than the true leave",
    )
    # The luck correction (docs/plans/deep_bot_luck_correction.md): self-play
    # rates each refill's luck, and the value network may train on its results
    # less the luck.
    luck_samples: int = param(
        DRAW_SAMPLES,
        f"self-play rates each refill's luck against this many draws (.luck): "
        f"{DRAW_SAMPLES}, which the draw network needs, or 0 = none",
    )
    value_wld_loss: str = param(
        CROSS_ENTROPY,
        "the value network's value loss: 'cross_entropy', or 'expected_score_mse', which "
        "value_luck_weight needs",
        choices=WLD_LOSSES,
    )
    value_luck_weight: float = param(
        0.0, "the share of each row's luck subtracted from its result; 0 = none"
    )
    value_luck_source: str = param(
        "baseline",
        "whose luck the value network subtracts: 'baseline', or 'network' (the draw "
        "network's where it rated a refill)",
        choices=tuple(LUCK_SOURCES),
    )
    # The prefilter research (deep_bot/prefilter.py), in self-play only:
    # about one test turn a game, whose valued moves are also the action-value
    # network's labels.
    prefilter_probability: float = param(
        0.048,
        "the share of self-play turns DeepBot tests, valuing every move, for the prefilter "
        "research and the action-value network's labels",
    )
    prefilter_keep_k: int = param(
        50,
        "keep every game with a test whose best is outside static equity's top K, for the "
        "prefilter research (data/prefilter_misses/, never evicted)",
    )
    # The rows-clocks, in generations of this workload's rows. At the defaults
    # a generation is ~100K rows a model: the warmup the standalone recipes'
    # 200K rows, the average 5M.
    warmup_generations: int = param(2, "linear LR warmup length, in generations")
    averaging_generations: int = param(
        50, "schedule_free: the deployed average covers at most the last this many generations"
    )
    rack_lr: float = param(0.0, "rack inference learning rate; 0 = its optimizer arm's default")
    value_lr: float = param(0.0, "value network learning rate; 0 = its optimizer arm's default")
    draw_lr: float = param(0.0, "draw network learning rate; 0 = its optimizer arm's default")
    action_lr: float = param(
        0.0, "action-value network learning rate; 0 = its optimizer arm's default"
    )
    # The trainer's held-out scores of each generation, before it trains on it.
    score_games: int = param(
        1000, "games of each generation the trainer scores the newest release on; 0 = all"
    )
    baseline_every_generations: int = param(
        10, "the trainer also scores release 0 on every Nth generation, beside the newest"
    )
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
        if self.seed_tag and (self.seed_rack_tag or self.seed_value_tag):
            raise ParamsError("give seed_tag or seed_rack_tag and seed_value_tag, not both")
        if self.action_head_layers < 0:
            raise ParamsError(f"action_head_layers must be >= 0, got {self.action_head_layers}")
        for name in ("rack_window", "value_window", "draw_window", "action_window"):
            if getattr(self, name) < 1:
                raise ParamsError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.match_games < 2 or self.match_games % 2:
            raise ParamsError(f"match_games must be even and >= 2, got {self.match_games}")
        if self.score_games < 0 or self.baseline_every_generations < 1:
            raise ParamsError("need score_games >= 0 and baseline_every_generations >= 1")
        if self.match_seed == 0:
            raise ParamsError("match_seed must not be 0, which play_game reads as a random seed")
        if self.candidates < 0:
            raise ParamsError(f"candidates must be >= 0, got {self.candidates}")
        if self.explore_plies_mean < 0 or self.explore_moves < 1 or self.explore_temperature <= 0:
            raise ParamsError(
                "need explore_plies_mean >= 0, explore_moves >= 1 and explore_temperature > 0"
            )
        if not 0 < self.games_per_chunk <= GAMES_PER_CHUNK:
            raise ParamsError(
                f"games_per_chunk must be in 1..{GAMES_PER_CHUNK}, got {self.games_per_chunk}"
            )
        for name in ("value_belief_fraction", "prefilter_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ParamsError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if self.luck_samples not in (0, DRAW_SAMPLES):
            raise ParamsError(f"luck_samples must be 0 or {DRAW_SAMPLES}, got {self.luck_samples}")
        if self.value_luck_weight < 0:
            raise ParamsError("value_luck_weight must be >= 0")
        if self.value_luck_weight > 0 and (
            self.value_wld_loss != "expected_score_mse" or self.luck_samples == 0
        ):
            raise ParamsError(
                "value_luck_weight needs value_wld_loss=expected_score_mse and luck_samples > 0"
            )
        if self.value_luck_source not in ("baseline", "network"):
            raise ParamsError("value_luck_source must be 'baseline' or 'network'")
        for name in (
            "search_candidates",
            "search_ply_moves",
            "search_first_deals",
            "prefilter_keep_k",
        ):
            if getattr(self, name) < 1:
                raise ParamsError(f"{name} must be >= 1, got {getattr(self, name)}")
        if 0 < self.analysis_search_deals < self.search_first_deals:
            raise ParamsError("analysis_search_deals must be 0 or >= search_first_deals")
        if self.search_plies < 0:
            raise ParamsError(f"search_plies must be >= 0, got {self.search_plies}")

    @property
    def window(self) -> int:
        """The generations behind the cursor the tag keeps: the longer of the
        models' windows. The controller reads it for its copy of a remote
        trainer's generations."""
        return max(self.rack_window, self.value_window, self.draw_window, self.action_window)


def deepbot_spec(leaf: Path, leave: Path, params) -> str:
    """The --player spec of the params' DeepBot, endgame solved, on a
    release's value network and rack inference model."""
    spec = (
        f"--type=deepbot-endgame --value-model={leaf} --rack-inference={leave} "
        f"--candidates={params.candidates} --opp-leaves={params.opp_leaves} "
        f"--explore-moves={params.explore_moves} "
        f"--explore-temperature={params.explore_temperature}"
    )
    if params.belief_mode:
        spec += " --belief-mode"
    return spec


def release_spec(root: Path, number: int, params) -> str:
    """DeepBot on release `number` of the releases laid out under `root`: a
    tag's, or a measure slot's inbox."""
    leaf, leave = (root / release.export_rel(number, kind) for kind in (VALUE, RACK))
    return deepbot_spec(leaf, leave, params)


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
    """A chunk's sidecars, and its prefilter misses' (prefilter.MISSES_DIR):
    the .forgone the rack inference rows and the belief tool read, then the
    .belief under the rack inference model `leave`, the one the chunk's
    release played with."""
    misses = chunk_dir / prefilter.MISSES_DIR
    for d in (chunk_dir, misses) if misses.is_dir() else (chunk_dir,):
        forgone.write_sidecars(d, threads)
        beliefs.write_sidecars(d, leave, threads)


def prefilter_options(params) -> str:
    """DeepBot's options for self-play's prefilter test turns."""
    return (
        f" --prefilter-probability={params.prefilter_probability}"
        f" --prefilter-keep-k={params.prefilter_keep_k}"
    )


def luck_model(paths: TagPaths, number: int, params) -> Path | None:
    """The draw network self-play rates luck by on release `number`: the
    release's, where it holds one and self-play rates luck at all."""
    if params.luck_samples == 0 or DRAW not in release.models(paths, number):
        return None
    return release.export_path(paths, number, DRAW)


def release_cycle(ctx: WorkerContext) -> Cycle:
    """A cycle on the newest release the worker holds."""
    paths = ctx.tag_paths()
    number = newest_release(ctx)
    print(f"playing release {number}")
    leave = release.export_path(paths, number, RACK)
    return Cycle(
        release_spec(paths.root, number, ctx.params) + prefilter_options(ctx.params),
        functools.partial(write_chunk_sidecars, leave),
        luck_model(paths, number, ctx.params),
    )


def run_generate(ctx: WorkerContext) -> int:
    """Hidden-leaves DeepBot self-play on the newest release, each game
    opening with DeepBot's exploratory plies, each chunk with its .forgone and
    .belief sidecars and its .prefilter where its games made prefilter
    records, and its prefilter misses delivered beside the generations."""
    return generate_cycles(
        ctx,
        functools.partial(release_cycle, ctx),
        CHUNK_SIDECARS,
        face_up_leaves=False,
        random_opening_mean=ctx.params.explore_plies_mean,
        games_per_chunk=ctx.params.games_per_chunk,
        optional_suffixes=OPTIONAL_CHUNK_SIDECARS,
        side_dirs=(prefilter.MISSES_DIR,),
        luck_samples=ctx.params.luck_samples,
    )


def release_files(paths: TagPaths, params) -> list[str]:
    """The generate role's RoleSpec.tag_files: the newest release's files."""
    return LAYOUT.newest_files(paths)


def seed_files(paths: TagPaths, params) -> list[str]:
    """The train role's RoleSpec.tag_files: the seeds."""
    return seeds.files(paths, SEEDED)


def seed_sources(params, mount_root: Path) -> dict[str, Path]:
    """Each seeded model's seed: the previous generation's rolling
    checkpoint, which holds them all, or the standalone tags'. Raises
    ParamsError if a tag is missing or has no checkpoint."""
    if params.seed_tag:
        return dict.fromkeys(SEEDED, seeds.checkpoint_of(params.seed_tag, WORKLOAD, mount_root))
    return {kind: seeds.source(params, kind, mount_root) for kind in SEEDED}


def finalize(spec, paths: TagPaths, params: DeepBotParams) -> DeepBotParams:
    """Copy the seeds under the new tag, failing here, where the operator
    sees it and before anything is copied, if a seed is missing."""
    seeds.install(paths, seed_sources(params, paths.mount_root))
    return params


def backfill_exports(paths: TagPaths, params, number: int) -> tuple[Path, Path]:
    """The positions_backfill.Exports of release `number`: its value network and rack
    inference model, which its analysis drew the opponent's leaves from."""
    return release.export_path(paths, number, VALUE), release.export_path(paths, number, RACK)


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
    """The rack inference model the Positions tab charts the opponent's rack
    under at `generation`, and its label: the release of that number, whose
    analysis the tab shows and which played the generation's self-play."""
    return release.export_path(paths, generation, RACK), f"release {generation}"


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
        value_positions.POSITIONS_DIR,
        prefilter.MISSES_DIR,
    ),
    primary_params=(
        "seed_tag",
        "seed_rack_tag",
        "seed_value_tag",
        "value_wld_loss",
        "value_luck_weight",
        "value_luck_source",
    ),
)
