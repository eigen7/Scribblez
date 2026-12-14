"""The action-value network as the deep_bot trainer drives it
(docs/plans/deep_bot_action_values.md): the model (action_value/model.py)
trained one epoch over a window of generations' labeled turns, the
.actionvalues sidecars self-play's test turns write; read on held-out games
against every move each labeled turn valued, beside static equity; and
exported into each release, which does not serve it yet.

Its trunk's shape and its optimizer arm are the value network's, whose trunk
a new one starts from (deep_bot/units.py). A window without labels, such as
the generations a tag played before self-play wrote them, trains nothing.

The unit owns the model, its optimizer and the optimizer's arm. The trainer
owns the cursor, the checkpoint and the record.
"""

import functools
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from scribblez.action_value.loss import LossConfig, losses, readings
from scribblez.action_value.model import BLANK_TILE, ActionValueModel, HeadShape
from scribblez.action_value.onnx_export import export_onnx
from scribblez.dataset import SlogDataset
from scribblez.ffi import LeaveValueArrays
from scribblez.generational.controls import progress_line
from scribblez.generational.optim import build_optim_arm, build_optimizer
from scribblez.position_eval.trainer import recalibration_batches
from scribblez.train_common import timed_print
from scribblez.value_net.model import LAYOUT as VALUE_LAYOUT
from scribblez.value_net.unit import FORMAT_KEY, LEAVE_VALUES_KEY, model_shape

TASK = "action_value"
EVAL_TASK = "action_value_eval"
INPUTS = ("input_spatial", "input_scalar", "input_moves")
# An eval row holds room for every move of all but the rarest turns, so a
# batch is a few of them.
EVAL_BATCH = 8
# The rack's blank count in a row's scalars: the mover's leave block's blank.
BLANK_SCALAR = VALUE_LAYOUT["my_leave0"] + BLANK_TILE
# The held-out turns' groups: every turn, and racks with and without a blank.
GROUPS = ("", "blank_", "plain_")


@dataclass(frozen=True)
class ActionValueParams:
    """The unit's params. A new action-value network takes the value
    network's under the same names (units.unit_params), so the trunk's shape
    and the arm are the value network's."""

    # The trunk (value_net/model.py's ValueNetShape).
    trunk: str
    width: int
    depth: int
    num_heads: int
    normalize_scalar: bool
    # The optimizer arm (generational/optim.py).
    optimizer: str
    lr: float
    lr_warmup_rows: int
    lr_cycle_rows: int
    averaging_window_rows: int
    weight_decay: float
    adam_beta2: float
    grad_clip: float
    batch_size: int
    # The rows: generations, labeled turns per game per generation (0 = all).
    window: int
    turns_per_game: int
    max_rows: int
    # The head (model.py's HeadShape).
    head_width: int = HeadShape.width
    head_layers: int = HeadShape.layers
    head_heads: int = HeadShape.heads
    head_cross_width: int = HeadShape.cross_width
    # The loss (loss.py's LossConfig).
    temperature: float = LossConfig.temperature
    top_margin: float = LossConfig.top_margin
    lambda_rank: float = LossConfig.lambda_rank
    lambda_top: float = LossConfig.lambda_top
    lambda_all: float = LossConfig.lambda_all


@dataclass
class EpochResult:
    loss: float  # mean total loss over the epoch's batches
    rows_trained: int


def loss_config(params: ActionValueParams) -> LossConfig:
    return LossConfig(
        params.temperature,
        params.top_margin,
        params.lambda_rank,
        params.lambda_top,
        params.lambda_all,
    )


def trimmed(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`batch` without the move slots past its last valid one, which hold no
    move in any row: most turns fill few of a row's slots."""
    valid = batch["move_valid"]
    used = int(valid.any(dim=0).nonzero().max()) + 1 if valid.any() else 1
    out = dict(batch)
    for name in ("input_moves", "move_value", "move_valid"):
        out[name] = batch[name][:, :used]
    return out


def _trunk_forward(model: ActionValueModel, spatial, scalar):
    """The trunk alone, which is all BatchNorm recalibration needs to run."""
    return model.trunk_features(spatial, scalar)


class ActionValueUnit:
    def __init__(self, params: ActionValueParams, device):
        self.params = params
        self.device = device
        head = HeadShape(
            params.head_width, params.head_layers, params.head_heads, params.head_cross_width
        )
        self.model = ActionValueModel(model_shape(params), head).to(device)
        self.optimizer = build_optimizer(self.model, params)
        self.loss = loss_config(params)
        self.leave_values = LeaveValueArrays().content_hash
        self.optim_arm = None

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def versions(self) -> dict:
        """What a checkpoint of this model must match to be resumed: the
        value network's, whose rows its positions are."""
        return {FORMAT_KEY: VALUE_LAYOUT["format_version"], LEAVE_VALUES_KEY: self.leave_values}

    def start(self, recorder, rows_trained: int):
        """Take up the optimizer's schedule at `rows_trained`, once the
        checkpoint is loaded."""
        self.optim_arm = build_optim_arm(recorder, self.params, self.optimizer, rows_trained)

    def _on_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in trimmed(batch).items()}

    def _logits(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        # bf16, as the value network trains.
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.model(*(batch[name] for name in INPUTS))

    def train(self, window: list[Path], gen: int, rows_trained: int, cpu):
        """One epoch over `window` as generation `gen`'s, the rows-clock at
        `rows_trained`. Returns the epoch's result and its seconds, and leaves
        the model as it is evaluated and served (optim_arm.eval_mode). A
        window without labels leaves the model as it was."""
        params = self.params
        ds = SlogDataset(
            window,
            task=TASK,
            post_move=False,
            apply_symmetry=True,
            num_workers=cpu.dataloader_workers,
        )
        timed_print(
            f"generation {gen}: action window {[d.name for d in window]} "
            f"({ds.num_games} games, {ds.num_samples} labeled turns)"
        )
        if ds.num_samples == 0:
            return EpochResult(0.0, rows_trained), 0.0
        batches = ds.iter_batches(
            params.batch_size,
            seed=gen * 1000003,
            turns_per_game=params.turns_per_game,
            epoch_index=gen,
        )
        t0 = time.time()
        self.optim_arm.train_mode()
        self.model.train()
        total = torch.zeros((), device=self.device)
        on_batch = functools.partial(progress_line, gen)
        last_progress = 0.0
        n_batches = 0
        for n_batches, batch in enumerate(batches, 1):
            if self.optim_arm.lr_fn is not None:
                for group in self.optimizer.param_groups:
                    group["lr"] = self.optim_arm.lr_fn(rows_trained)
            batch = self._on_device(batch)
            loss = losses(self._logits(batch), batch["move_value"], batch["move_valid"], self.loss)
            self.optimizer.zero_grad()
            loss["total"].backward()
            if params.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), params.grad_clip)
            self.optimizer.step()
            total += loss["total"].detach()
            rows_trained += len(batch["move_valid"])
            if time.time() - last_progress > 1.0:
                on_batch(n_batches, n_batches * params.batch_size, time.time() - t0, rows_trained)
                last_progress = time.time()
        elapsed = time.time() - t0
        self.optim_arm.eval_mode(
            self.model,
            recalibration_batches(ds, params, gen, self.device),
            forward_fn=_trunk_forward,
        )
        return EpochResult(float(total) / max(n_batches, 1), rows_trained), elapsed

    @torch.no_grad()
    def evaluate(self, root, cpu) -> dict[str, float]:
        """The readings (loss.readings) on the labeled turns of the games
        under `root` (directories or .slog files), each against every move it
        valued: their means by GROUPS, each group's names prefixed by it, with
        each group's turn count; none without labeled turns."""
        ds = SlogDataset(
            root,
            task=EVAL_TASK,
            post_move=False,
            apply_symmetry=False,
            num_workers=cpu.dataloader_workers,
        )
        if ds.num_samples == 0:
            return {}
        self.model.eval()
        sums = {g: defaultdict(float) for g in GROUPS}
        counts = dict.fromkeys(GROUPS, 0)
        for raw in ds.iter_batches(EVAL_BATCH, seed=0):
            batch = self._on_device(raw)
            r = readings(
                self._logits(batch), batch["move_value"], batch["move_valid"], batch["input_moves"]
            )
            blank = batch["input_scalar"][:, BLANK_SCALAR] > 0
            for group, rows in zip(GROUPS, (torch.ones_like(blank), blank, ~blank), strict=True):
                counts[group] += int(rows.sum())
                for name, v in r.items():
                    sums[group][name] += float(v[rows].sum())
        out: dict[str, float] = {}
        for group in GROUPS:
            out[f"eval_{group}positions"] = counts[group]
            for name, total in sums[group].items():
                out[f"eval_{group}{name}"] = total / max(counts[group], 1)
        return out

    def export(self, path: Path, provenance: dict):
        """Export the model to `path`, into the release."""
        export_onnx(self.model, path, leave_values=self.leave_values, provenance=provenance)
