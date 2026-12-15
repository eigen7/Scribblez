"""Phase 1's TensorRT timing (docs/plans/deep_bot_action_values.md,
"Phases"): what a head row costs against a trunk row.

Builds, with trtexec in FP16, a release's value network and action-value
networks of the same trunk shape at random weights, one per head form (a
count of head attention layers, 0 the factored head), and times their GPU
compute alone (no copies) at a few shapes. The value network's cost a row is
read at --value-rows rows a call. An action-value network's is read at each
positions-by-moves shape: its trunk row is its time at one move a position
over the positions, and its head row is the slope of its time over the moves.
A JSON summary goes to `<out>/timing.json`.

    python py/scripts/action_value/trt_timing.py \\
        --value-model /workspace/mount/tags/deep_bot/mse-net-1/releases/release_000421/value.onnx \\
        --out /workspace/mount/action-values/timing
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import torch
from scribblez.action_value.model import LAYOUT, ActionValueModel, HeadShape
from scribblez.action_value.onnx_export import export_onnx
from scribblez.trunk_arms import TRUNK_TRANSFORMER
from scribblez.value_net.model import ValueNetShape

TRTEXEC = "/opt/tensorrt/bin/trtexec"
WORKSPACE = "--memPoolSize=workspace:8192M"
MEAN_MS = re.compile(r"GPU Compute Time: .*?mean = ([0-9.]+) ms")


def run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return done.stdout


def shape_spec(dims: dict[str, tuple[int, ...]]) -> str:
    return ",".join(f"{name}:{'x'.join(map(str, d))}" for name, d in dims.items())


def build(onnx_path: Path, engine: Path, lo: dict, opt: dict, hi: dict):
    run(
        [
            TRTEXEC,
            f"--onnx={onnx_path}",
            "--fp16",
            WORKSPACE,
            f"--minShapes={shape_spec(lo)}",
            f"--optShapes={shape_spec(opt)}",
            f"--maxShapes={shape_spec(hi)}",
            f"--saveEngine={engine}",
            "--skipInference",
        ]
    )


def time_ms(engine: Path, dims: dict) -> float:
    """The mean GPU compute time of one call at `dims`, in ms."""
    out = run(
        [
            TRTEXEC,
            f"--loadEngine={engine}",
            f"--shapes={shape_spec(dims)}",
            "--noDataTransfers",
            "--useSpinWait",
            "--duration=3",
        ]
    )
    match = MEAN_MS.search(out)
    if not match:
        raise RuntimeError(f"no GPU compute time in trtexec's output for {engine}")
    return float(match.group(1))


def value_dims(rows: int) -> dict:
    return {"input_spatial": (rows, 83, 15, 15), "input_scalar": (rows, 126)}


def action_dims(positions: int, moves: int) -> dict:
    return value_dims(positions) | {"input_moves": (positions, moves, LAYOUT["move_floats"])}


def time_value_net(value_onnx: Path, out: Path, rows: list[int]) -> dict:
    engine = out / "value.plan"
    build(value_onnx, engine, value_dims(1), value_dims(max(rows)), value_dims(max(rows)))
    return {str(n): time_ms(engine, value_dims(n)) / n for n in rows}


def time_action_net(
    model: ActionValueModel, out: Path, positions: list[int], moves: list[int]
) -> dict:
    name = f"action_{model.head_shape.layers}"
    onnx_path = out / f"{name}.onnx"
    export_onnx(model, onnx_path)
    engine = out / f"{name}.plan"
    build(
        onnx_path,
        engine,
        action_dims(1, 1),
        action_dims(max(positions), 512),
        action_dims(max(positions), max(moves)),
    )
    times = {f"{b}x{s}": time_ms(engine, action_dims(b, s)) for b in positions for s in moves}
    rows = {}
    for b in positions:
        lo, hi = min(moves), max(moves)
        rows[str(b)] = {
            "trunk_row_ms": times[f"{b}x{lo}"] / b,
            "head_row_ms": (times[f"{b}x{hi}"] - times[f"{b}x{lo}"]) / (b * (hi - lo)),
        }
    return {"times_ms": times, "per_row": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--value-model", required=True, help="a release's value.onnx")
    p.add_argument("--out", required=True, help="where the exports, plans and summary go")
    p.add_argument("--width", type=int, default=64, help="the value network's trunk width")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--head-layers", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--value-rows", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--positions", type=int, nargs="+", default=[16, 64])
    p.add_argument("--moves", type=int, nargs="+", default=[1, 64, 512, 2048])
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"value_row_ms": time_value_net(Path(a.value_model), out, a.value_rows)}
    torch.manual_seed(0)
    trunk = ValueNetShape(TRUNK_TRANSFORMER, a.width, a.depth, a.num_heads)
    for layers in a.head_layers:
        model = ActionValueModel(trunk, HeadShape(a.width, layers))
        summary[f"head_layers_{layers}"] = time_action_net(model, out, a.positions, a.moves)
        print(json.dumps({layers: summary[f"head_layers_{layers}"]["per_row"]}))
    (out / "timing.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["value_row_ms"]))


if __name__ == "__main__":
    main()
