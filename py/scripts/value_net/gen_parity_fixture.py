#!/usr/bin/env python3
"""Generate the fixture for the value network TensorRT parity test.

The engine serves DeepBot's value network from its ONNX export through
TensorRT (nn::ValueNetSpec). This script records the PyTorch outputs as ground truth for
engine/tests/test_value_net_parity.cpp. py/tools/gpu_parity.py runs it; to
run it by hand, from py/:

    python3 -m scripts.value_net.gen_parity_fixture --out-dir /tmp/value_fixture

Files written into --out-dir:
  * model.onnx      -- a randomly initialized conv model, stamped with
                       LEAVE_VALUES as its leave values.
  * leave_values.txt -- LEAVE_VALUES.
  * inputs.bin      -- N rows x the row's floats, spatial then scalar, as
                       ValueNetInputEncoder::encode writes them.
  * expected.bin    -- N x EXPECTED_FLOATS float32: each row's outputs in
                       OUTPUTS order, each flattened row-major (a per-square
                       head plane by plane), as PyTorch computes them.

Random weights and rows are deliberate: the check is the inference stack's
fidelity, not a trained model's.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scribblez.value_net.model import LAYOUT, ValueNetModel, ValueNetShape
from scribblez.value_net.onnx_export import OUTPUTS, export_onnx

BOARD_SIZE = 15
SPATIAL_PLANES = LAYOUT["spatial_planes"]
SCALAR_SIZE = LAYOUT["scalar_floats"]
SPATIAL_FLOATS = SPATIAL_PLANES * BOARD_SIZE * BOARD_SIZE
LEAVE_VALUES = "parity-fixture-leave-values"
# wld (3), score_diff (2), ownership (5 x 225), square_points (2 x 225),
# going_out (3), end_points (2): test_value_net_parity.cpp's kExpectedFloats.
EXPECTED_FLOATS = 3 + 2 + 5 * 225 + 2 * 225 + 3 + 2


def build_model(seed: int) -> ValueNetModel:
    torch.manual_seed(seed)
    shape = ValueNetShape(trunk="conv", width=8, depth=2, num_heads=1)
    model = ValueNetModel(shape)
    with torch.no_grad():
        for p in model.heads.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return model.eval()


@torch.no_grad()
def reference(model: ValueNetModel, rows: np.ndarray) -> np.ndarray:
    spatial = torch.from_numpy(
        rows[:, :SPATIAL_FLOATS].reshape(-1, SPATIAL_PLANES, BOARD_SIZE, BOARD_SIZE)
    )
    out = model(spatial, torch.from_numpy(rows[:, SPATIAL_FLOATS:]))
    flat = torch.cat([out[name].reshape(len(rows), -1) for name in OUTPUTS], dim=1)
    assert flat.shape[1] == EXPECTED_FLOATS
    return flat.numpy().astype(np.float32)


def random_rows(rng: np.random.Generator, n: int) -> np.ndarray:
    """Rows shaped like the encoder's: 0/1 planes, small non-negative scalars."""
    spatial = (rng.random((n, SPATIAL_FLOATS)) < 0.1).astype(np.float32)
    scalar = rng.integers(0, 4, (n, SCALAR_SIZE)).astype(np.float32)
    scalar[:, LAYOUT["score_diff"] : LAYOUT["bag_after_refills0"]] = rng.standard_normal(
        (n, LAYOUT["bag_after_refills0"] - LAYOUT["score_diff"]), dtype=np.float32
    )
    bag = np.zeros((n, LAYOUT["bag_buckets"]), dtype=np.float32)
    bag[np.arange(n), rng.integers(0, LAYOUT["bag_buckets"], n)] = 1.0
    scalar[:, LAYOUT["bag_after_refills0"] :] = bag
    return np.concatenate([spatial, scalar], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--num-rows", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(args.seed)
    provenance = {"tag": "parity-fixture", "generation": 0}
    export_onnx(model, out / "model.onnx", leave_values=LEAVE_VALUES, provenance=provenance)
    (out / "leave_values.txt").write_text(LEAVE_VALUES)

    rows = random_rows(np.random.default_rng(args.seed), args.num_rows)
    (out / "inputs.bin").write_bytes(rows.tobytes())
    (out / "expected.bin").write_bytes(reference(model, rows).tobytes())
    print(f"Wrote the value network fixture ({args.num_rows} rows) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
