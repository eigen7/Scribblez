"""The draw network as the deep_bot trainer drives it
(docs/plans/deep_bot_luck_correction.md, "The draw network"): the residual
model (draw_net/model.py) trained one epoch over a window of generations'
draw_value rows, each its actual draw only, against the drawer's expected
result; scored on held-out games beside the baseline it corrects; and
exported for the generators' raters.

Its shape and optimizer arm are the value network's, whose trunk a new one
starts from (deep_bot/units.py). The head's last layer starts at zero, so a
new draw network rates exactly as the baseline does.

The unit owns the model, its optimizer and the optimizer's arm. The trainer
owns the cursor, the checkpoint and the record.
"""

import functools
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scribblez.dataset import SlogDataset
from scribblez.draw_net.baseline import Baseline, logit
from scribblez.draw_net.model import HEAD_WIDTH, DrawValueModel
from scribblez.draw_net.onnx_export import export_onnx
from scribblez.ffi import LeaveValueArrays
from scribblez.generational.controls import progress_line
from scribblez.generational.optim import build_optim_arm, build_optimizer
from scribblez.position_eval.trainer import recalibration_batches
from scribblez.train_common import timed_print
from scribblez.value_net.model import LAYOUT
from scribblez.value_net.unit import FORMAT_KEY, LEAVE_VALUES_KEY, model_shape

TASK = "draw_value"
EVAL_BATCH = 1024


@dataclass(frozen=True)
class DrawNetParams:
    """The unit's params. A new draw network takes the value network's
    under the same names (units.unit_params), so the shape and the arm are
    the value network's."""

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
    # The rows: generations, turns per game per generation (0 = all).
    window: int
    turns_per_game: int
    max_rows: int
    head_width: int = HEAD_WIDTH


@dataclass
class EpochResult:
    loss: float  # mean log loss over the drawn rows
    rows_trained: int


def expected_result(batch: dict) -> torch.Tensor:
    """The drawer's result, P(W) + P(D)/2, of each row of `batch`."""
    wld = batch["wld"].float()
    return wld[:, 0] + 0.5 * wld[:, 1]


def _context_forward(model: DrawValueModel, spatial, scalar):
    """The trunk alone, which is all BatchNorm recalibration needs to run."""
    return model.context_features(spatial, scalar)


class DrawNetUnit:
    def __init__(self, params: DrawNetParams, device):
        self.params = params
        self.device = device
        shape = model_shape(params)
        self.model = DrawValueModel(shape, params.head_width, residual=True).to(device)
        self.optimizer = build_optimizer(self.model, params)
        self.leave_values = LeaveValueArrays().content_hash
        self.baseline = Baseline()
        self.optim_arm = None

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def versions(self) -> dict:
        """What a checkpoint of this model must match to be resumed: the
        value network's, whose rows its contexts are."""
        return {FORMAT_KEY: LAYOUT["format_version"], LEAVE_VALUES_KEY: self.leave_values}

    def start(self, recorder, rows_trained: int):
        """Take up the optimizer's schedule at `rows_trained`, once the
        checkpoint is loaded."""
        self.optim_arm = build_optim_arm(recorder, self.params, self.optimizer, rows_trained)

    def _base(self, batch: dict) -> torch.Tensor:
        """(B,) the baseline's logit of each row's own draw."""
        draws = batch["input_draw"].numpy()[:, None, :]
        probs = self.baseline.draw_probs(batch, draws)[:, 0]
        return torch.from_numpy(logit(probs)).float().to(self.device)

    def _losses(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each row's log loss under the network and under the baseline, and
        the mask of the rows that drew (a refill from an empty bag draws
        nothing)."""
        device = self.device
        base = self._base(batch)
        # bf16 for the network only, as the value network trains.
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = self.model(
                batch["input_spatial"].to(device),
                batch["input_scalar"].to(device),
                batch["input_draw"].to(device),
                base,
            )
        target = expected_result(batch).to(device)
        drew = (batch["drew"][:, 0] > 0).to(device)
        network = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
        baseline = F.binary_cross_entropy_with_logits(base, target, reduction="none")
        return network, baseline, drew

    def train(self, window: list[Path], gen: int, rows_trained: int, cpu):
        """One epoch over `window` as generation `gen`'s, the rows-clock at
        `rows_trained`. Returns the epoch's result and its seconds, and leaves
        the model as it is evaluated and served (optim_arm.eval_mode)."""
        params = self.params
        ds = SlogDataset(window, task=TASK, apply_symmetry=True, num_workers=cpu.dataloader_workers)
        timed_print(
            f"generation {gen}: draw window {[d.name for d in window]} "
            f"({ds.num_games} games, {ds.num_samples} rows)"
        )
        batches = ds.iter_batches(
            params.batch_size,
            seed=gen * 1000003,
            turns_per_game=params.turns_per_game,
            epoch_index=gen,
            drop_last=True,
        )
        t0 = time.time()
        self.optim_arm.train_mode()
        self.model.train()
        total = torch.zeros((), device=self.device)
        rows = torch.zeros((), device=self.device)
        on_batch = functools.partial(progress_line, gen)
        last_progress = 0.0
        for n_batches, batch in enumerate(batches, 1):
            if self.optim_arm.lr_fn is not None:
                for group in self.optimizer.param_groups:
                    group["lr"] = self.optim_arm.lr_fn(rows_trained)
            network, _, drew = self._losses(batch)
            drawn = drew.sum()
            loss = (network * drew).sum() / drawn.clamp(min=1)
            self.optimizer.zero_grad()
            loss.backward()
            if params.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), params.grad_clip)
            self.optimizer.step()
            total += loss.detach() * drawn
            rows += drawn
            rows_trained += len(drew)
            if time.time() - last_progress > 1.0:
                on_batch(n_batches, n_batches * params.batch_size, time.time() - t0, rows_trained)
                last_progress = time.time()
        elapsed = time.time() - t0
        self.optim_arm.eval_mode(
            self.model,
            recalibration_batches(ds, params, gen, self.device),
            forward_fn=_context_forward,
        )
        return EpochResult(float(total / rows.clamp(min=1)), rows_trained), elapsed

    @torch.no_grad()
    def evaluate(self, root, cpu) -> dict[str, float]:
        """The log loss of the drawer's expected result on the refills of the
        games under `root` (directories or .slog files), each rated after its
        actual draw by the network and by the baseline it corrects."""
        ds = SlogDataset(root, task=TASK, apply_symmetry=False, num_workers=cpu.dataloader_workers)
        self.model.eval()
        sums = np.zeros(3)
        for batch in ds.iter_batches(EVAL_BATCH, seed=0):
            network, baseline, drew = self._losses(batch)
            sums += [float((network * drew).sum()), float((baseline * drew).sum()), int(drew.sum())]
        rows = max(sums[2], 1)
        return {
            "eval_logloss": sums[0] / rows,
            "eval_logloss_baseline": sums[1] / rows,
            "eval_rows": int(sums[2]),
        }

    def export(self, path: Path, provenance: dict):
        """Export the model to `path` for the generators' raters."""
        export_onnx(self.model, path, leave_values=self.leave_values, provenance=provenance)
