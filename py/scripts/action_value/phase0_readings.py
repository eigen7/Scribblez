"""Phase 0's readings (docs/plans/deep_bot_action_values.md, "Phases"), as
docs/deep_bot_action_values_phase0_results.md took them. Three subcommands:

    trace: an Nsight Systems trace's network calls. Export the trace with
        `nsys export --type sqlite`; the value network's calls are found by
        their device-side leaf encoder (rows a call = its grid), and each
        --model NAME:PLANES's by the host-to-device copy of its spatial input
        (rows a call = the copy's bytes over PLANES x 225 floats).
    trtexec: a model's GPU compute time a call against rows a call, alone, on
        one FP16 plan built with trtexec for 1 through --max-rows rows.
    bus: pinned host-to-device copy bandwidth by copy size, alone and while
        another stream computes.

    python py/scripts/action_value/phase0_readings.py trace selfplay.sqlite \\
        --model rack:242 --model draw:83
    python py/scripts/action_value/phase0_readings.py trtexec value.onnx \\
        --input input_spatial:83x15x15 --input input_scalar:126 --opt-rows 1024 \\
        --max-rows 4096 --plan-dir /workspace/mount/action-values/phase0/trtexec
    python py/scripts/action_value/phase0_readings.py bus
"""

import argparse
import re
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

TRTEXEC = "/opt/tensorrt/bin/trtexec"
MEAN_MS = re.compile(r"GPU Compute Time: .*?mean = ([0-9.]+) ms")
SQUARES = 225
LEAF_ENCODER = "leaf_encode_kernel"
ROW_PERCENTILES = [10, 50, 90]


# --- trace ---------------------------------------------------------------------


def busy_seconds(intervals: list[tuple[int, int]]) -> float:
    """The length of the union of `intervals` (ns), in seconds."""
    total, (cur_start, cur_end) = 0, intervals[0]
    for start, end in sorted(intervals)[1:]:
        if start > cur_end:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return (total + cur_end - cur_start) / 1e9


def call_kernel_us(call_starts: np.ndarray, kernels: list[tuple[int, int]]) -> np.ndarray:
    """Each call's kernel time on its stream (us): the kernels between its start and the next's."""
    starts = np.array([s for s, _ in kernels])
    durations = np.array([e - s for s, e in kernels])
    call = np.searchsorted(call_starts, starts, side="right") - 1
    mine = call >= 0
    return np.bincount(call[mine], weights=durations[mine], minlength=len(call_starts)) / 1e3


def print_rows(name: str, rows: np.ndarray, kernel_us: np.ndarray):
    pct = np.percentile(rows, ROW_PERCENTILES).astype(int)
    print(
        f"{name}: {len(rows)} calls, {rows.sum()} rows, rows a call mean {rows.mean():.1f}, "
        f"p10/50/90 {pct.tolist()}; kernel time {kernel_us.sum() / 1e6:.2f} s, "
        f"{kernel_us.sum() / rows.sum():.2f} us a row"
    )
    for r in sorted(set(rows.tolist()))[:4]:
        mine = rows == r
        print(
            f"    {r} rows: {mine.sum()} calls, median {np.median(kernel_us[mine]):.0f} us a call"
        )


def value_calls(db: sqlite3.Connection, by_stream: dict):
    encodes = db.execute(
        "select start, gridX from CUPTI_ACTIVITY_KIND_KERNEL where shortName in "
        "(select id from StringIds where value like ?) order by start",
        (f"%{LEAF_ENCODER}%",),
    ).fetchall()
    if not encodes:
        return
    d2h = dict(
        db.execute(
            "select streamId, count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = 2 "
            "group by streamId"
        ).fetchall()
    )
    stream = next(s for s, n in d2h.items() if n == len(encodes) and s in by_stream)
    starts = np.array([s for s, _ in encodes])
    rows = np.array([g for _, g in encodes])
    print_rows(f"value network (stream {stream})", rows, call_kernel_us(starts, by_stream[stream]))
    kernels = np.array(by_stream[stream])
    last_end = np.maximum.accumulate(kernels[:, 1])
    idx = np.searchsorted(kernels[:, 0], starts[1:], side="left") - 1
    ends = np.where(idx >= 0, last_end[idx.clip(0)], starts[:-1])
    gaps = (starts[1:] - np.maximum(ends, starts[:-1])) / 1e3
    pct = np.percentile(gaps, ROW_PERCENTILES).astype(int)
    print(f"    gaps between calls: p10/50/90 {pct.tolist()} us, {gaps.clip(0).sum() / 1e6:.2f} s")


def small_calls(db: sqlite3.Connection, by_stream: dict, name: str, planes: int):
    row_bytes = planes * SQUARES * 4
    copies = db.execute(
        "select streamId, start, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = 1 "
        "and bytes % ? = 0 order by start",
        (row_bytes,),
    ).fetchall()
    streams = {s for s, _, _ in copies if s in by_stream}
    if not streams:
        print(f"{name}: no calls")
        return
    stream = max(streams, key=lambda s: sum(1 for c in copies if c[0] == s))
    mine = [(start, b) for s, start, b in copies if s == stream]
    starts = np.array([s for s, _ in mine])
    rows = np.array([b // row_bytes for _, b in mine])
    print_rows(f"{name} (stream {stream})", rows, call_kernel_us(starts, by_stream[stream]))


def trace(args):
    db = sqlite3.connect(args.sqlite)
    kernels = db.execute(
        "select start, end, streamId from CUPTI_ACTIVITY_KIND_KERNEL order by start"
    ).fetchall()
    by_stream: dict[int, list[tuple[int, int]]] = {}
    for start, end, stream in kernels:
        by_stream.setdefault(stream, []).append((start, end))
    first, last = kernels[0][0], max(e for _, e, _ in kernels)
    print(
        f"span {(last - first) / 1e9:.2f} s, GPU busy on any stream "
        f"{busy_seconds([(s, e) for s, e, _ in kernels]):.2f} s"
    )
    for stream, iv in sorted(by_stream.items(), key=lambda kv: -len(kv[1])):
        if len(iv) >= 1000:
            print(f"  stream {stream}: {len(iv)} kernels, busy {busy_seconds(iv):.2f} s")
    value_calls(db, by_stream)
    for model in args.model:
        name, planes = model.split(":")
        small_calls(db, by_stream, name, int(planes))


# --- trtexec -------------------------------------------------------------------


def shapes(inputs: list[str], rows: int) -> str:
    return ",".join(f"{i.split(':')[0]}:{rows}x{i.split(':')[1]}" for i in inputs)


def run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return done.stdout


def trtexec(args):
    plan = Path(args.plan_dir) / f"{Path(args.onnx).stem}_{args.opt_rows}_{args.max_rows}.plan"
    if not plan.exists():
        run(
            [
                TRTEXEC,
                f"--onnx={args.onnx}",
                "--fp16",
                f"--minShapes={shapes(args.input, 1)}",
                f"--optShapes={shapes(args.input, args.opt_rows)}",
                f"--maxShapes={shapes(args.input, args.max_rows)}",
                f"--saveEngine={plan}",
            ]
        )
    rows = 1
    while rows <= args.max_rows:
        out = run(
            [
                TRTEXEC,
                f"--loadEngine={plan}",
                f"--shapes={shapes(args.input, rows)}",
                "--noDataTransfers",
                "--useCudaGraph",
                "--duration=2",
                "--warmUp=500",
            ]
        )
        ms = float(MEAN_MS.search(out).group(1))
        print(f"{rows:5d} rows: {1e3 * ms:8.0f} us a call, {1e3 * ms / rows:7.2f} us a row")
        rows *= 2


# --- bus -----------------------------------------------------------------------

COPY_BYTES = [8 << 10, 64 << 10, 384 << 10, 4 << 20, 64 << 20]
MATMULS = 2000  # several seconds of 4096^2 FP16 matmuls, past a copy rate's second


def copy_rate(n_bytes: int, stream: torch.cuda.Stream, seconds: float = 1.0) -> float:
    """Pinned host-to-device copies of n_bytes on `stream`, in GB/s."""
    host = torch.empty(n_bytes, dtype=torch.uint8).pin_memory()
    dst = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    copies, t0 = 0, time.perf_counter()
    with torch.cuda.stream(stream):
        while time.perf_counter() - t0 < seconds:
            for _ in range(32):
                dst.copy_(host, non_blocking=True)
            stream.synchronize()
            copies += 32
    return n_bytes * copies / (time.perf_counter() - t0) / 1e9


def bus(_args):
    copies, compute = torch.cuda.Stream(), torch.cuda.Stream()
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for n in COPY_BYTES:
        alone = copy_rate(n, copies)
        with torch.cuda.stream(compute):
            for _ in range(MATMULS):
                a @ a
        under = copy_rate(n, copies)
        overlapped = not compute.query()
        compute.synchronize()
        print(
            f"{n >> 10:6d} KiB: {alone:5.1f} GB/s alone, {under:5.1f} GB/s under compute"
            f"{'' if overlapped else ' (compute ended first)'}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("trace")
    p.add_argument("sqlite")
    p.add_argument("--model", action="append", default=[], help="NAME:PLANES of a small-call model")
    p.set_defaults(fn=trace)
    p = sub.add_parser("trtexec")
    p.add_argument("onnx")
    p.add_argument("--input", action="append", required=True, help="NAME:DIMS after the batch")
    p.add_argument("--opt-rows", type=int, required=True)
    p.add_argument("--max-rows", type=int, required=True)
    p.add_argument("--plan-dir", required=True)
    p.set_defaults(fn=trtexec)
    sub.add_parser("bus").set_defaults(fn=bus)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
