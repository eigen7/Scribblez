#!/usr/bin/env python3
"""Whether a draw network beats the luck correction's baseline, before any of
it is served (docs/plans/deep_bot_luck_correction.md, phase 2a).

It trains a draw network (draw_net/model.py), its trunk started from a
deep_bot tag's current value network, on the tag's training window; rates
every refill after a turn of held-out games that already carry the
baseline's .luck sidecars, each against draws sampled from its bag; writes
copies of those sidecars with the network's luck in place of the baseline's
(the opening racks keep the baseline's, which the task has no row for); and
scores both with the tag's value network through the trainer's own held-out
read, so the two noise reductions compare directly. From py/:

    python3 -m scripts.draw_net.offline_eval --tag v2 --heldout <dir of .slog + .luck>
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scribblez import workloads
from scribblez.dataset import SlogDataset
from scribblez.deep_bot import KINDS, VALUE, unit_set, units
from scribblez.deep_bot.trainer import DeepBotState
from scribblez.draw_net.model import DrawValueModel
from scribblez.ffi import struct_dtype
from scribblez.paths import TagPaths, add_mount_root_argument

TASK = "draw_value"
BATCH = 512


class Cpu:
    dataloader_workers = 4


def expected_result(batch: dict) -> torch.Tensor:
    wld = batch["wld"].float()
    return wld[:, 0] + 0.5 * wld[:, 1]


def train(model: DrawValueModel, dirs: list[Path], epochs: int, device) -> None:
    """Train on the draw rows of `dirs`: binary cross-entropy of the drawer's
    expected result, rows that drew nothing masked out."""
    trunk = list(model.trunk.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("trunk.")]
    opt = torch.optim.AdamW([{"params": trunk, "lr": 1e-4}, {"params": rest, "lr": 1e-3}])
    ds = SlogDataset(dirs, task=TASK, apply_symmetry=True, num_workers=Cpu.dataloader_workers)
    model.train()
    for epoch in range(epochs):
        t0, total, rows = time.time(), 0.0, 0
        for b in ds.iter_batches(BATCH, seed=epoch):
            drew = b["drew"][:, 0].to(device) > 0
            logits = model(
                b["input_spatial"].to(device),
                b["input_scalar"].to(device),
                b["input_draw"].to(device),
            )
            target = expected_result(b).to(device)
            loss = F.binary_cross_entropy_with_logits(logits[drew], target[drew])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * int(drew.sum())
            rows += int(drew.sum())
        print(f"epoch {epoch}: loss {total / rows:.4f} over {rows} rows, {time.time() - t0:.0f} s")


@torch.no_grad()
def rate(model: DrawValueModel, slog: Path, samples: int, device, rng) -> dict:
    """(game, turn) -> the network's luck of each refill after a turn of
    `slog`'s games: its rating of the actual draw less its mean over
    `samples` draws from the bag."""
    model.eval()
    out = {}
    ds = SlogDataset(slog, task=TASK, apply_symmetry=False, num_workers=Cpu.dataloader_workers)
    for b in ds.iter_batches(BATCH, seed=0):
        drew = b["drew"][:, 0].numpy() > 0
        draw, bag, event = b["input_draw"].numpy(), b["bag"].numpy(), b["event"].numpy()
        draws = np.zeros((len(draw), samples + 1, draw.shape[1]), dtype=np.float32)
        draws[:, 0] = draw
        for i in np.flatnonzero(drew):
            k = int(draw[i].sum())
            draws[i, 1:] = rng.multivariate_hypergeometric(bag[i].astype(np.int64), k, size=samples)
        context = model.context_features(
            b["input_spatial"].to(device), b["input_scalar"].to(device)
        )
        v = torch.sigmoid(model.rate(context, torch.from_numpy(draws).to(device))).cpu().numpy()
        luck = v[:, 0] - v[:, 1:].mean(axis=1)
        for i in np.flatnonzero(drew):
            out[(int(event[i, 0]), int(event[i, 1]))] = float(luck[i])
    return out


def write_network_luck(slog: Path, luck: dict, out_dir: Path) -> int:
    """A copy of `slog` (a symlink) and its .luck in `out_dir`, the latter
    with the network's luck wherever it rated the refill; returns how many it
    replaced."""
    header_t, entry_t = struct_dtype("LuckFileHeader"), struct_dtype("LuckEntry")
    raw = slog.with_suffix(".luck").read_bytes()
    header = np.frombuffer(raw, header_t, 1)
    entries = np.frombuffer(raw, entry_t, offset=header_t.itemsize).copy()
    replaced = 0
    for e in entries:
        key = (int(e["game"]), int(e["turn"]))
        if key in luck:
            e["baseline"] = luck[key]
            replaced += 1
    (out_dir / slog.name).symlink_to(slog.resolve())
    (out_dir / slog.with_suffix(".luck").name).write_bytes(header.tobytes() + entries.tobytes())
    return replaced


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_mount_root_argument(ap)
    ap.add_argument("--tag", required=True, help="the deep_bot tag to train from and score with")
    ap.add_argument("--heldout", type=Path, required=True, help=".slog files with .luck")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--samples", type=int, default=64, help="draws each refill is rated against")
    ap.add_argument("--out", type=Path, required=True, help="where the copies go")
    args = ap.parse_args()
    device = torch.device("cuda")
    paths = TagPaths(args.tag, "deep_bot", Path(args.mount_root))
    spec = workloads.WORKLOADS["deep_bot"]
    params = spec.params_cls(**json.loads((paths.root / "task.json").read_text())["params"])
    by_kind = units.build_units(paths, params, device, KINDS)
    unit_set.resume(by_kind, paths, device, DeepBotState)
    value = by_kind[VALUE]

    model = DrawValueModel.from_value_net(value.model).to(device)
    train_dirs = sorted(paths.data_dir.glob("generations/gen_*"))
    print(f"training on {len(train_dirs)} generations")
    train(model, train_dirs, args.epochs, device)

    shutil.rmtree(args.out, ignore_errors=True)
    for arm in ("baseline", "network"):
        (args.out / arm).mkdir(parents=True)
    rng = np.random.default_rng(0)
    replaced = 0
    for slog in sorted(args.heldout.glob("*.slog")):
        luck = rate(model, slog, args.samples, device, rng)
        replaced += write_network_luck(slog, luck, args.out / "network")
        (args.out / "baseline" / slog.name).symlink_to(slog.resolve())
        shutil.copy(slog.with_suffix(".luck"), args.out / "baseline")
    print(f"network luck for {replaced} refills")
    for arm in ("baseline", "network"):
        m = value.evaluate([args.out / arm], Cpu())
        keys = ("eval_target_var_raw", "eval_target_var_luck", "eval_model_mse_raw")
        keys += ("eval_model_mse_luck", "eval_luck_noise_cut_min")
        print(arm, {k: round(m[k], 4) for k in keys})


if __name__ == "__main__":
    main()
