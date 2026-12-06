"""The value_net workload: DeepBot's value network
(value_net/model.py), trained on HastyBot self-play with the endgame
solved, so a leaf, whatever its bag holds, is valued as the rest of such a
game would go. HastyBot was the policy SubtreeBot's rollouts played their two
plies with; for DeepBot this is generation 0.

It is generational, like position_eval: any number of generators deliver
hidden-leaves HastyBot self-play into staging, and the singleton trainer
trains one epoch per generation over a sliding window, hosting the tag's data
home. Self-play has no random openings, so every eligible turn's outcome
follows the policy alone.

The tag's beliefs about the opponent's leave are one rack inference model's,
pinned at task creation (`rack_inference_tag`, `rack_inference_generation`).
The trainer writes each generation's and the held-out games' .belief sidecars
under it before training on them (value_net/beliefs.py), and the
matches draw DeepBot's opponent leaves from it.

The match_eval role (scribblez/match_eval) plays every
`match_every_generations`th export as DeepBot (engine agent/deep_bot.h, the
value network valuing HastyBot's best moves with no search) against a fixed
opponent.
After each match the slot analyzes the known positions under the same export
(value_net/positions.py), which the Positions tab shows, over more
opponent leaves (`analysis_opp_leaves`) than the matches can afford. The
backfill role adds the positions the manifest gains later to the analyses
already made (workloads/positions_backfill.py).
"""

from dataclasses import dataclass, replace
from pathlib import Path

from cloud.runtime_abi import RUNTIME_TORCH

from scribblez import params as params_mod
from scribblez.generational.optimizer_arms import OPTIMIZER_SCHEDULE_FREE, OPTIMIZERS
from scribblez.generational.scheduler import TICK_FOR_TASK
from scribblez.match_eval import runner as match_runner
from scribblez.params import param
from scribblez.paths import MATCH_RESULTS_DIR, TagPaths
from scribblez.trunk_arms import NORMALIZE_SCALAR_HELP, TRUNK_CONV, TRUNK_TRANSFORMER, TRUNKS
from scribblez.value_net import positions as value_positions
from scribblez.value_net.wld_loss import (
    CROSS_ENTROPY,
    EXPECTED_SCORE_MSE,
    LUCK_SOURCES,
    WLD_LOSSES,
)
from scribblez.workloads import known_position_inputs, positions_backfill
from scribblez.workloads.base import (
    TRT_WORKSPACE_GB,
    RoleSpec,
    SlotPlan,
    StatsSpec,
    WorkerContext,
    WorkloadSpec,
    resolve_input,
)
from scribblez.workloads.pinned_exports import export_generation, pinned_generation
from scribblez.workloads.position_eval import TRAINER_STATS
from scribblez.workloads.selfplay_gen import GENERATOR_STATS, STAGING_DIR, generate, hasty_spec

RACK_INFERENCE = "rack_inference"
# Where a remote trainer or match slot finds the pinned rack inference model.
RACK_INPUT = "inputs/rack_inference.onnx"

# position_eval's, plus the writing of each generation's sidecars.
VALUE_NET_TRAINER_STATS = StatsSpec(
    unit=TRAINER_STATS.unit,
    phases={**TRAINER_STATS.phases, "sidecar_s": "sidecars"},
    background=TRAINER_STATS.background,
)


@dataclass(frozen=True)
class ValueNetParams:
    # Generation.
    games_per_generation: int = param(20000, "self-play games per generation")
    open_ahead: int = param(
        4, "generations kept open ahead of the trainer's cursor before generators are parked"
    )
    hasty_temperature: float = param(0.0, "HastyBot softmax temperature (0 = greedy)")
    hasty_top_k: int = param(10, "HastyBot candidate count when the temperature is > 0")
    # Held-out games, played by the trainer itself (rack_inference/holdout.py).
    holdout_games: int = param(2000, "held-out self-play games the trainer evaluates on")
    # Training window.
    window: int = param(4, "generations trained over (sliding window); <=0 keeps all")
    turns_per_game: int = param(
        5,
        "turns trained per game per generation; 0 = every eligible turn. A game has about 20 "
        "eligible turns and stays in the window for `window` generations, each taking the next "
        "turns of a fixed per-game order, so 5 x 4 trains each turn once: all the data, no reuse",
    )
    max_rows: int = param(
        -1, "stop the trainer after this many rows (-1 = run until paused)", end=True
    )
    belief_fraction: float = param(
        0.5,
        "the fraction of training rows in belief mode, reading the opponent's leave as the "
        "mover's belief about it (the generation's .belief sidecars) instead of the true leave",
    )
    # Optimization.
    batch_size: int = param(256, "minibatch size")
    optimizer: str = param(
        OPTIMIZER_SCHEDULE_FREE,
        "optimizer arm (scribblez/generational/optim.py): 'wsd', 'muon' or 'schedule_free'",
        choices=OPTIMIZERS,
    )
    lr: float = param(0.0, "learning rate; 0 = the arm's own default")
    lr_warmup_rows: int = param(200_000, "linear LR warmup length, in rows trained")
    lr_cycle_rows: int = param(
        2_000_000, "period of the WSD schedule's cycle, in rows trained; unused by schedule_free"
    )
    averaging_window_rows: int = param(
        20_000_000,
        "schedule_free: the deployed average covers at most the last this many rows trained "
        "(uniform before then); unused by wsd and muon",
    )
    weight_decay: float = param(1e-4, "AdamW weight decay on weight matrices and conv kernels")
    adam_beta2: float = param(0.999, "Adam's second-moment decay rate (beta2)")
    grad_clip: float = param(0.0, "clip each step's gradient to this global norm; 0 = no clipping")
    # Loss.
    lambda_wld: float = param(1.0, "WLD loss weight")
    lambda_sd: float = param(0.0002, "score-diff loss weight")
    huber_delta_mean: float = param(10.0, "Huber delta, score-diff mean head")
    huber_delta_std: float = param(10.0, "Huber delta, score-diff std head")
    lambda_ownership: float = param(
        0.1, "ownership loss weight (per-square cross-entropy over the empty squares)"
    )
    lambda_points: float = param(
        1.0, "square-points loss weight (per-square mean and variance, in units of 100 points)"
    )
    lambda_going_out: float = param(0.1, "going-out loss weight (three-way cross-entropy)")
    lambda_end_points: float = param(
        1.0, "end-of-game points loss weight (mean and variance, in units of 100 points)"
    )
    lambda_norm_input: float = param(
        1e-6,
        "weight of the mean square of the normalization layers' inputs, whose scale the task "
        "losses cannot see and which otherwise grows past FP16's range (scribblez/norm_inputs.py)",
    )
    # The value head's loss, and the luck correction
    # (docs/plans/deep_bot_luck_correction.md).
    wld_loss: str = param(
        CROSS_ENTROPY,
        "the value head's loss: 'cross_entropy' against the result, or 'expected_score_mse', "
        "the squared error of P(W) + P(D)/2, which the luck correction needs",
        choices=WLD_LOSSES,
    )
    luck_weight: float = param(
        0.0,
        "the share of each row's luck (the .luck sidecars') subtracted from its result; "
        "needs expected_score_mse; 0 = none",
    )
    luck_source: str = param(
        "baseline",
        "whose luck the correction subtracts: 'baseline', or 'network' (the draw network's "
        "where it rated a refill, the baseline's elsewhere)",
        choices=tuple(LUCK_SOURCES),
    )
    # Model (value_net/model.py).
    trunk: str = param(
        TRUNK_TRANSFORMER,
        "'transformer': cell, tile-register and global tokens through plain attention layers; "
        "'conv': the residual conv tower, ~3x the transformer's TensorRT throughput at equal FLOPs",
        choices=TRUNKS,
    )
    width: int = param(64, "trunk width (channels)")
    depth: int = param(4, "transformer layers, or conv residual blocks")
    num_heads: int = param(2, "transformer attention heads (head dim = width / heads)")
    normalize_scalar: bool = param(True, f"conv trunk: {NORMALIZE_SCALAR_HELP}")
    # The beliefs' rack inference model.
    rack_inference_tag: str = param(
        "",
        "the rack_inference tag whose model the tag's beliefs are under: the trainer's .belief "
        "sidecars and DeepBot's opponent leaves in the matches; required",
    )
    rack_inference_generation: int = param(
        -1,
        "which generation of rack_inference_tag (-1: its latest export, pinned at task "
        "creation), the same for the whole tag",
    )
    # Match eval (the match_eval role): DeepBot against a fixed opponent.
    match_every_generations: int = param(
        10, "match-eval cadence: play a match for every Nth exported generation; 0 disables"
    )
    match_opponent: str = param(
        "--type=hastybot-endgame", "the fixed opponent's --player spec, e.g. --type=sim"
    )
    match_pairs: int = param(
        5000, "mirrored game pairs per generation's match; every match plays all of them"
    )
    match_seed: int = param(
        1,
        "base game seed for matches, fixed per tag so every generation faces identical deals; "
        "must be nonzero",
    )
    match_candidates: int = param(10, "DeepBot's candidates: HastyBot's best by static equity")
    match_opp_leaves: int = param(
        16, "the opponent's leaves DeepBot values each candidate over, drawn from the belief"
    )
    # 128 draws over every legal move of the known positions are ~3.7M value
    # network calls a generation, an estimated 80 s at the ~48K a second
    # measured in October for DeepBot's host path; 16 sample the belief too
    # coarsely to tell the value network's error from its draws'.
    analysis_opp_leaves: int = param(
        128, "the opponent's leaves the Positions tab's analysis values each move over"
    )

    def __post_init__(self):
        if self.wld_loss not in WLD_LOSSES:
            raise params_mod.ParamsError(f"wld_loss must be one of {WLD_LOSSES}")
        if self.luck_weight < 0:
            raise params_mod.ParamsError(f"luck_weight must be >= 0, got {self.luck_weight}")
        if self.luck_source not in LUCK_SOURCES:
            raise params_mod.ParamsError(f"luck_source must be one of {tuple(LUCK_SOURCES)}")
        if self.luck_weight > 0 and self.wld_loss != EXPECTED_SCORE_MSE:
            raise params_mod.ParamsError("luck_weight needs wld_loss=expected_score_mse")


# The trainer's peak GPU memory in GiB, measured 2026-10-23 on the RTX 5000 Ada
# as position_eval's figures are (workloads/position_eval.py): the process as
# nvidia-smi sees it, CUDA context included, over generations of training
# (compiled, bf16) and the held-out eval that follows each, on version 2 rows
# with the join planes. Version 3's rows are smaller, so these bound it.
#
#   transformer  1.76 GiB  (torch peak reserved 1.50)
#   conv         1.01 GiB  (torch peak reserved 0.71)
#
# Measured at the default architecture and batch size only (TRAINER_GPU_KEY);
# any other configuration has no figure, and the queue refuses to place it.
# The table holds each peak plus TRAINER_GPU_HEADROOM_GB.
TRAINER_GPU_HEADROOM_GB = 0.5
_MEASURED_GB = {TRUNK_TRANSFORMER: 1.76, TRUNK_CONV: 1.01}
# The params the measurements held fixed, at their defaults.
TRAINER_GPU_KEY = ("batch_size", "width", "depth", "num_heads")
# belief_sidecar_tool, which the trainer runs beside its own allocations before
# each generation (value_net/beliefs.py): 0.45 GiB over the GPU's
# baseline at 5 Hz nvidia-smi sampling, its plan cached, over 1000 held-out
# games with 16 draws (2026-11-25, RTX 5000 Ada), rounded up for the samples'
# gaps. Without the plan it first builds it, its scratch capped at
# TRT_WORKSPACE_GB.
_BELIEF_TOOL_MEASURED_GB = 0.5
# Match eval: DeepBot (a 64x4 value network, a rack_inference export) against
# HastyBot-endgame, its two TensorRT plans already cached, on the RTX 5000 Ada
# (2026-11-17): the conv value network at 28 threads over 1000 pairs peaked at
# 1.77 GiB, the transformer value network at 8 and at 28 threads over 100 pairs
# at 3.31 GiB. On a machine without the plans each engine first builds its plan,
# whose scratch is capped: the rack inference plan at TRT_WORKSPACE_GB, the
# value network plan at VALUE_TRT_WORKSPACE_GB (ValueNetSpec::kWorkspaceBytes,
# engine/include/nn/model_specs.h). The value network plan's cap, the larger, bounds
# that part: a bound, not a measurement (a cold transformer run peaked at
# 7.86 GiB in all).
VALUE_TRT_WORKSPACE_GB = 8.0
_MATCH_EVAL_MEASURED_GB = {TRUNK_TRANSFORMER: 3.31, TRUNK_CONV: 1.77}


def gpu_need(params, role: str) -> float | None:
    """The WorkloadSpec.gpu_need hook: GiB one slot of `role` needs."""
    if role == "generate":
        return 0.0
    # The backfill runs the match slot's analysis alone.
    if role in ("match_eval", positions_backfill.ROLE):
        return (
            _MATCH_EVAL_MEASURED_GB[params.trunk] + VALUE_TRT_WORKSPACE_GB + TRAINER_GPU_HEADROOM_GB
        )
    defaults = ValueNetParams()
    if any(getattr(params, k) != getattr(defaults, k) for k in TRAINER_GPU_KEY):
        return None
    return (
        _MEASURED_GB[params.trunk]
        + _BELIEF_TOOL_MEASURED_GB
        + TRT_WORKSPACE_GB
        + TRAINER_GPU_HEADROOM_GB
    )


def layout(params, vcpus: int, generator_threads: int | None) -> list[SlotPlan]:
    """The WorkloadSpec.layout hook: a trainer and a generator per machine, the
    generator on every vCPU (see position_eval's layout), plus match eval when
    its cadence is on."""
    roles = ["train", "generate"] + (["match_eval"] if params.match_every_generations > 0 else [])
    threads = {"generate": generator_threads or vcpus}
    return [SlotPlan(r, threads.get(r), gpu_need(params, r)) for r in roles]


def _leave_paths(params, mount_root: Path) -> TagPaths:
    return TagPaths(params.rack_inference_tag, RACK_INFERENCE, mount_root)


def finalize(spec, paths: TagPaths, params):
    """Pin the tag's rack inference model to a concrete generation at task
    creation, failing here, where the operator sees it, if it has no export."""
    if not params.rack_inference_tag:
        raise params_mod.ParamsError("rack_inference_tag is required")
    leave = pinned_generation(
        _leave_paths(params, paths.mount_root),
        params.rack_inference_generation,
        "rack_inference",
    )
    return replace(params, rack_inference_generation=leave)


def rack_model_path(params, mount_root: Path) -> Path:
    """The tag's pinned rack inference model on the controller's mount."""
    paths = _leave_paths(params, mount_root)
    return paths.onnx_path(
        export_generation(paths, params.rack_inference_generation, "rack_inference")
    )


def train_inputs(params, mount_root: Path) -> dict[str, Path]:
    """The train role's out-of-tag input: the pinned rack inference model,
    which its .belief sidecars are under."""
    return {RACK_INPUT: rack_model_path(params, mount_root)}


def inputs(params, mount_root: Path) -> dict[str, Path]:
    """The match_eval role's out-of-tag inputs: the pinned rack inference
    model and the known positions."""
    return {**train_inputs(params, mount_root), **known_position_inputs.inputs()}


def deepbot_player(ctx: WorkerContext, model: Path) -> tuple[str, bool]:
    """A value network export as the match plays it (match_eval.runner.Player):
    DeepBot with the endgame solved, under hidden leaves, as the value network
    trained."""
    p = ctx.params
    leave = resolve_input(ctx, RACK_INPUT, rack_model_path(p, ctx.mount_root))
    spec = (
        f"--type=deepbot-endgame --value-model={model} --rack-inference={leave} "
        f"--candidates={p.match_candidates} --opp-leaves={p.match_opp_leaves} --name=model"
    )
    return spec, False


def analyze_positions(ctx: WorkerContext, model: Path, gen: int) -> list[tuple[Path, str]]:
    """The match_eval.runner.AfterMatch of the slot: the export's analysis of
    the known positions, as the matches' DeepBot sees them."""
    p = ctx.params
    leave = resolve_input(ctx, RACK_INPUT, rack_model_path(p, ctx.mount_root))
    work = ctx.tag_paths().work_dir(ctx.worker_id) / "positions"
    doc = value_positions.analyze(
        known_position_inputs.load(ctx),
        model,
        leave,
        p.analysis_opp_leaves,
        p.match_candidates,
        work,
        ctx.threads,
    )
    path = work.parent / f"positions_gen_{gen:06d}.json"
    value_positions.write({"generation": gen, **doc}, path)
    return [(path, value_positions.rel(gen))]


def run_match(ctx: WorkerContext) -> int:
    """The match_eval role's runner: match_eval's, the exports playing as
    DeepBot, each one's analysis of the known positions delivered with its
    result."""
    return match_runner.run(ctx, deepbot_player, analyze_positions)


def backfill_exports(paths: TagPaths, params, gen: int) -> tuple[Path, Path]:
    """The positions_backfill.Exports of generation `gen`: its export, and the
    matches' pinned rack inference model."""
    return paths.onnx_path(gen), rack_model_path(params, paths.mount_root)


def belief_model(paths: TagPaths, params, generation: int) -> tuple[Path, str]:
    """The rack inference model the Positions tab charts the opponent's rack
    under, at any generation, and its label: the tag's pinned one."""
    label = f"{params.rack_inference_tag} gen {params.rack_inference_generation}, the tag's"
    return rack_model_path(params, paths.mount_root), label


def run_backfill(ctx: WorkerContext) -> int:
    return positions_backfill.run(ctx, backfill_exports)


def run_generate(ctx: WorkerContext) -> int:
    """Hidden-leaves HastyBot self-play without random openings."""
    return generate(ctx, hasty_spec(ctx.params), face_up_leaves=False, random_opening_mean=0.0)


SPEC = WorkloadSpec(
    name="value_net",
    title="Train DeepBot value network",
    params_cls=ValueNetParams,
    roles=(
        RoleSpec(
            name="generate",
            title="Generator",
            background=True,
            runner="scribblez.workloads.value_net:run_generate",
            stats=GENERATOR_STATS,
        ),
        RoleSpec(
            name="train",
            title="Trainer (GPU)",
            runner="scribblez.value_net.trainer:run",
            runtime=RUNTIME_TORCH,
            ingest="scribblez.generational.train_ingest:tick",
            inputs="scribblez.workloads.value_net:train_inputs",
            singleton=True,
            kinds=("local", "ssh"),
            gpu=True,
            stats=VALUE_NET_TRAINER_STATS,
        ),
        RoleSpec(
            name="match_eval",
            title="Match eval (GPU)",
            background=True,
            runner="scribblez.workloads.value_net:run_match",
            dispatch="scribblez.match_eval.dispatch:tick",
            inputs="scribblez.workloads.value_net:inputs",
            singleton=True,
            kinds=("local", "ssh"),
            gpu=True,
            stats=StatsSpec(unit="games", phases={"match_s": "match play"}),
        ),
        RoleSpec(
            name=positions_backfill.ROLE,
            title="Positions backfill (GPU)",
            background=True,
            runner="scribblez.workloads.value_net:run_backfill",
            singleton=True,
            kinds=("local",),
            gpu=True,
            stats=positions_backfill.STATS,
        ),
    ),
    scheduler=TICK_FOR_TASK,
    progress="scribblez.generational.scheduler:progress",
    complete="scribblez.generational.scheduler:complete",
    pace_role="train",
    collected_dirs=(STAGING_DIR, MATCH_RESULTS_DIR, value_positions.POSITIONS_DIR),
    layout="scribblez.workloads.value_net:layout",
    gpu_need="scribblez.workloads.value_net:gpu_need",
    finalize="scribblez.workloads.value_net:finalize",
)
