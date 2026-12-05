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
from scribblez.draw_net.baseline import Baseline
from scribblez.draw_net.model import TILE_KINDS, DrawValueModel
from scribblez.draw_net.onnx_export import export_onnx
from scribblez.ffi import struct_dtype
from scribblez.paths import TagPaths, add_mount_root_argument

TASK = "draw_value"
BATCH = 512
# The value network row's per-tile blocks (engine encoding/value_net_input_encoder.h).
MY_LEAVE0, UNSEEN0 = 0, 2 * TILE_KINDS
EPS = 1e-4


class Cpu:
    dataloader_workers = 4


def expected_result(batch: dict) -> torch.Tensor:
    wld = batch["wld"].float()
    return wld[:, 0] + 0.5 * wld[:, 1]


def base_probs(baseline: Baseline, batch: dict, draws: np.ndarray) -> np.ndarray:
    """(B, M) the baseline's win probability of `draws` (B, M, TILE_KINDS)
    in each of `batch`'s contexts: the leave plus the draw, at the drawer's
    lead, with the draw's tiles no longer unseen."""
    scalar = batch["input_scalar"].numpy()
    leave = scalar[:, MY_LEAVE0 : MY_LEAVE0 + TILE_KINDS]
    unseen = scalar[:, UNSEEN0 : UNSEEN0 + TILE_KINDS].sum(axis=1)
    b, m = draws.shape[:2]
    racks = (leave[:, None, :] + draws).reshape(b * m, TILE_KINDS)
    spread = np.repeat(batch["spread"].numpy()[:, 0], m)
    after = np.repeat(unseen, m) - draws.sum(axis=2).reshape(-1)
    return baseline.win_prob(spread, racks, after).reshape(b, m)


def logit(p: np.ndarray) -> torch.Tensor:
    p = np.clip(p, EPS, 1 - EPS)
    return torch.from_numpy(np.log(p / (1 - p))).float()


def train(model: DrawValueModel, dirs: list[Path], epochs: int, device, baseline) -> None:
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
            base = None
            if model.residual:
                draw = b["input_draw"].numpy()[:, None, :]
                base = logit(base_probs(baseline, b, draw)[:, 0]).to(device)
            logits = model(
                b["input_spatial"].to(device),
                b["input_scalar"].to(device),
                b["input_draw"].to(device),
                base,
            )
            target = expected_result(b).to(device)
            loss = F.binary_cross_entropy_with_logits(logits[drew], target[drew])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * int(drew.sum())
            rows += int(drew.sum())
        print(f"epoch {epoch}: loss {total / rows:.4f} over {rows} rows, {time.time() - t0:.0f} s")


@torch.no_grad()
def rate(model: DrawValueModel, slog: Path, samples: int, device, rng, baseline) -> tuple:
    """(game, turn) -> the network's luck of each refill after a turn of
    `slog`'s games: its rating of the actual draw less its mean over
    `samples` draws from the bag; and the same for this module's baseline."""
    model.eval()
    out, base_out = {}, {}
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
        p_base = base_probs(baseline, b, draws)
        base = logit(p_base).to(device) if model.residual else None
        v = model.rate(context, torch.from_numpy(draws).to(device), base)
        v = torch.sigmoid(v).cpu().numpy()
        luck = v[:, 0] - v[:, 1:].mean(axis=1)
        base_luck = p_base[:, 0] - p_base[:, 1:].mean(axis=1)
        for i in np.flatnonzero(drew):
            key = (int(event[i, 0]), int(event[i, 1]))
            out[key], base_out[key] = float(luck[i]), float(base_luck[i])
    return out, base_out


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
    ap.add_argument("--residual", action="store_true", help="learn a correction to the baseline")
    ap.add_argument("--tile-tokens", action="store_true", help="draws read the tiles' tokens")
    ap.add_argument("--export", type=Path, help="also export the trained model's ONNX here")
    args = ap.parse_args()
    device = torch.device("cuda")
    paths = TagPaths(args.tag, "deep_bot", Path(args.mount_root))
    spec = workloads.WORKLOADS["deep_bot"]
    params = spec.params_cls(**json.loads((paths.root / "task.json").read_text())["params"])
    by_kind = units.build_units(paths, params, device, KINDS)
    unit_set.resume(by_kind, paths, device, DeepBotState)
    value = by_kind[VALUE]

    options = {"residual": args.residual, "tile_tokens": args.tile_tokens}
    model = DrawValueModel.from_value_net(value.model, **options).to(device)
    baseline = Baseline()
    train_dirs = sorted(paths.data_dir.glob("generations/gen_*"))
    print(f"training {options} on {len(train_dirs)} generations")
    train(model, train_dirs, args.epochs, device, baseline)
    if args.export:
        export_onnx(
            model, args.export, leave_values=value.leave_values, provenance={"tag": args.tag}
        )
        model.train()

    shutil.rmtree(args.out, ignore_errors=True)
    for arm in ("baseline", "network"):
        (args.out / arm).mkdir(parents=True)
    rng = np.random.default_rng(0)
    replaced, ours, engines = 0, [], []
    entry_t, header_t = struct_dtype("LuckEntry"), struct_dtype("LuckFileHeader")
    for slog in sorted(args.heldout.glob("*.slog")):
        luck, base_luck = rate(model, slog, args.samples, device, rng, baseline)
        replaced += write_network_luck(slog, luck, args.out / "network")
        (args.out / "baseline" / slog.name).symlink_to(slog.resolve())
        shutil.copy(slog.with_suffix(".luck"), args.out / "baseline")
        raw = slog.with_suffix(".luck").read_bytes()
        for e in np.frombuffer(raw, entry_t, offset=header_t.itemsize):
            key = (int(e["game"]), int(e["turn"]))
            if key in base_luck:
                ours.append(base_luck[key])
                engines.append(float(e["baseline"]))
    print(f"network luck for {replaced} refills")
    # The two baselines sample different draws, so they agree up to that.
    print(f"this module's baseline vs the engine's: corr {np.corrcoef(ours, engines)[0, 1]:.3f}")
    for arm in ("baseline", "network"):
        m = value.evaluate([args.out / arm], Cpu())
        keys = ("eval_target_var_raw", "eval_target_var_luck", "eval_model_mse_raw")
        keys += ("eval_model_mse_luck", "eval_luck_noise_cut_min")
        print(arm, {k: round(m[k], 4) for k in keys})


if __name__ == "__main__":
    main()
