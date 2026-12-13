"""Phase 1's offline training of the action-value network
(docs/plans/deep_bot_action_values.md, "Phases"): the network trained on
.slog directories whose games carry .belief and .actionvalues sidecars
(action_value_sidecar_tool), and read on held-out directories every
`eval_every` steps, against every legal move of each held-out turn. Each
reading is a line of `<out>/readings.jsonl`; the final weights go to
`<out>/model.pt`.

    python -m scribblez.action_value.train --train gen_417 gen_418 --holdout gen_421 \\
        --out /workspace/mount/action-values/runs/factored --head-layers 0
"""

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from scribblez.action_value.loss import LossConfig, losses, readings
from scribblez.action_value.model import ActionValueModel, ActionValueShape
from scribblez.dataset import SlogDataset
from scribblez.train_common import timed_print
from scribblez.value_net.model import LAYOUT as VALUE_LAYOUT

TRAIN_TASK = "action_value"
EVAL_TASK = "action_value_eval"
INPUTS = ("input_spatial", "input_scalar", "input_moves")
# The rack's blank count in a row's scalars: the mover's leave block, the
# blank's slot (Tile code 26).
BLANK_SCALAR = VALUE_LAYOUT["my_leave0"] + 26


@dataclass
class TrainParams:
    train: list[str]
    holdout: list[str]
    out: str
    shape: ActionValueShape
    loss: LossConfig = field(default_factory=LossConfig)
    batch_size: int = 64
    eval_batch_size: int = 8
    eval_positions: int = 2000
    steps: int = 20000
    eval_every: int = 1000
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    seed: int = 0
    workers: int = 8


def _to_device(batch: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _forward(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(*(batch[name] for name in INPUTS))


def lr_at(step: int, params: TrainParams) -> float:
    """Linear warmup, then cosine decay to zero at `params.steps`."""
    if step < params.warmup_steps:
        return params.lr * (step + 1) / params.warmup_steps
    progress = (step - params.warmup_steps) / max(params.steps - params.warmup_steps, 1)
    return params.lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def batches_forever(ds: SlogDataset, params: TrainParams):
    """Training batches, epoch after epoch, each epoch its own shuffle."""
    epoch = 0
    while True:
        yield from ds.iter_batches(
            params.batch_size, seed=params.seed * 1000 + epoch, drop_last=True
        )
        epoch += 1


# The held-out turns' groups: every turn, and racks with and without a blank.
GROUPS = ("", "blank_", "plain_")


@torch.no_grad()
def evaluate(model, ds: SlogDataset, params: TrainParams, device) -> dict[str, float]:
    """The readings' means over the first `eval_positions` held-out turns, by
    GROUPS, each group's names prefixed by it, with each group's turn count."""
    model.eval()
    sums = {g: defaultdict(float) for g in GROUPS}
    counts = dict.fromkeys(GROUPS, 0)
    for batch in ds.iter_batches(params.eval_batch_size, seed=0, apply_symmetry=False):
        batch = _to_device(batch, device)
        logits = _forward(model, batch)
        r = readings(logits, batch["move_value"], batch["move_valid"], batch["input_moves"])
        blank = batch["input_scalar"][:, BLANK_SCALAR] > 0
        for group, rows in zip(GROUPS, (torch.ones_like(blank), blank, ~blank), strict=True):
            counts[group] += int(rows.sum())
            for name, v in r.items():
                sums[group][name] += float(v[rows].sum())
        if counts[""] >= params.eval_positions:
            break
    model.train()
    out: dict[str, float] = {}
    for group in GROUPS:
        out[group + "positions"] = counts[group]
        for name, total in sums[group].items():
            out[group + name] = total / max(counts[group], 1)
    return out


def train(params: TrainParams):
    torch.manual_seed(params.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    out = Path(params.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(asdict(params), indent=2))
    train_ds = SlogDataset(
        params.train, task=TRAIN_TASK, post_move=False, num_workers=params.workers
    )
    holdout_ds = SlogDataset(
        params.holdout, task=EVAL_TASK, post_move=False, apply_symmetry=False, num_workers=4
    )
    timed_print(f"train {train_ds.num_samples} turns, holdout {holdout_ds.num_samples} turns")
    model = ActionValueModel(params.shape).to(device)
    timed_print(f"{sum(p.numel() for p in model.parameters())} parameters")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params.lr, weight_decay=params.weight_decay
    )
    readings_path = out / "readings.jsonl"
    running: dict[str, float] = defaultdict(float)
    t0 = time.time()
    for step, batch in enumerate(batches_forever(train_ds, params)):
        if step >= params.steps:
            break
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step, params)
        batch = _to_device(batch, device)
        terms = losses(
            _forward(model, batch), batch["move_value"], batch["move_valid"], params.loss
        )
        optimizer.zero_grad(set_to_none=True)
        terms["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), params.grad_clip)
        optimizer.step()
        for name, v in terms.items():
            running[name] += float(v.detach())
        if (step + 1) % params.eval_every == 0 or step + 1 == params.steps:
            line = {"step": step + 1, "seconds": round(time.time() - t0, 1)}
            line |= {f"loss_{k}": v / params.eval_every for k, v in running.items()}
            line |= evaluate(model, holdout_ds, params, device)
            running.clear()
            with readings_path.open("a") as f:
                f.write(json.dumps(line) + "\n")
            timed_print(
                f"step {line['step']}: loss {line['loss_total']:.4f} agree {line['agree']:.3f} "
                f"shortfall@1 {line['shortfall_1']:.5f} (equity {line['equity_shortfall_1']:.5f})"
            )
    torch.save(
        {"shape": asdict(params.shape), "model_state_dict": model.state_dict()}, out / "model.pt"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--train", nargs="+", required=True, help=".slog directories to train on")
    p.add_argument("--holdout", nargs="+", required=True, help=".slog directories to read on")
    p.add_argument("--out", required=True, help="output directory (outside any worktree)")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--head-width", type=int, default=64)
    p.add_argument("--head-layers", type=int, default=0, help="0: the factored head")
    p.add_argument("--temperature", type=float, default=LossConfig.temperature)
    p.add_argument("--top-margin", type=float, default=LossConfig.top_margin)
    p.add_argument("--lambda-rank", type=float, default=LossConfig.lambda_rank)
    p.add_argument("--lambda-top", type=float, default=LossConfig.lambda_top)
    p.add_argument("--lambda-all", type=float, default=LossConfig.lambda_all)
    for name in (
        "batch_size",
        "eval_positions",
        "steps",
        "eval_every",
        "warmup_steps",
        "seed",
        "workers",
    ):
        p.add_argument(
            "--" + name.replace("_", "-"),
            type=int,
            default=TrainParams.__dataclass_fields__[name].default,
        )
    p.add_argument("--lr", type=float, default=TrainParams.lr)
    a = p.parse_args()
    shape = ActionValueShape(a.width, a.depth, a.num_heads, a.head_width, a.head_layers)
    loss = LossConfig(a.temperature, a.top_margin, a.lambda_rank, a.lambda_top, a.lambda_all)
    train(
        TrainParams(
            train=a.train,
            holdout=a.holdout,
            out=a.out,
            shape=shape,
            loss=loss,
            batch_size=a.batch_size,
            eval_positions=a.eval_positions,
            steps=a.steps,
            eval_every=a.eval_every,
            warmup_steps=a.warmup_steps,
            seed=a.seed,
            workers=a.workers,
            lr=a.lr,
        )
    )


if __name__ == "__main__":
    main()
