#!/usr/bin/env python3
"""Generate the fixture for the draw network's TensorRT parity test.

The engine serves the luck correction's draw network from its ONNX export
through TensorRT (nn::DrawValueSpec). This script records the PyTorch
outputs as ground truth for engine/tests/test_draw_value_parity.cpp.
py/tools/gpu_parity.py runs it; to run it by hand, from py/:

    python3 -m scripts.draw_net.gen_parity_fixture --out-dir /tmp/draw_fixture

Files written into --out-dir/<trunk>/, for each of the conv and transformer
trunks:
  * model.onnx   -- a randomly initialized residual model, its head's last
                    layer perturbed off its zero start.
  * inputs.bin   -- N context rows, spatial then scalar, as the value
                    network's.
  * draws.bin    -- N x RATINGS x 27 float32 tile counts.
  * base.bin     -- N x RATINGS float32 baseline logits.
  * expected.bin -- N x RATINGS float32 logits, as PyTorch computes them.

Random weights and rows are deliberate: the check is the inference stack's
fidelity, not a trained model's.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scribblez.draw_net.model import TILE_KINDS, DrawValueModel
from scribblez.draw_net.onnx_export import RATINGS, export_onnx
from scribblez.value_net.model import ValueNetShape
from scripts.value_net.gen_parity_fixture import (
    BOARD_SIZE,
    SPATIAL_FLOATS,
    SPATIAL_PLANES,
    random_rows,
)

LEAVE_VALUES = "parity-fixture-leave-values"


TRUNKS = ("conv", "transformer")


def build_model(seed: int, trunk: str) -> DrawValueModel:
    torch.manual_seed(seed)
    shape = ValueNetShape(trunk=trunk, width=8, depth=2, num_heads=1)
    model = DrawValueModel(shape, residual=True)
    with torch.no_grad():
        for p in model.head.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return model.eval()


@torch.no_grad()
def reference(model, rows: np.ndarray, draws: np.ndarray, base: np.ndarray) -> np.ndarray:
    spatial = torch.from_numpy(
        rows[:, :SPATIAL_FLOATS].reshape(-1, SPATIAL_PLANES, BOARD_SIZE, BOARD_SIZE)
    )
    context = model.context_features(spatial, torch.from_numpy(rows[:, SPATIAL_FLOATS:]))
    out = model.rate(context, torch.from_numpy(draws), torch.from_numpy(base))
    return out.numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--num-rows", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    provenance = {"tag": "parity-fixture", "generation": 0}
    for trunk in TRUNKS:
        out = args.out_dir / trunk
        out.mkdir(parents=True, exist_ok=True)
        model = build_model(args.seed, trunk)
        export_onnx(model, out / "model.onnx", leave_values=LEAVE_VALUES, provenance=provenance)
        rng = np.random.default_rng(args.seed)
        rows = random_rows(rng, args.num_rows)
        draws = rng.integers(0, 3, (args.num_rows, RATINGS, TILE_KINDS)).astype(np.float32)
        base = rng.standard_normal((args.num_rows, RATINGS), dtype=np.float32)
        (out / "inputs.bin").write_bytes(rows.tobytes())
        (out / "draws.bin").write_bytes(draws.tobytes())
        (out / "base.bin").write_bytes(base.tobytes())
        (out / "expected.bin").write_bytes(reference(model, rows, draws, base).tobytes())
    print(f"Wrote the draw network fixtures ({args.num_rows} rows each) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
