#!/usr/bin/env python3
"""Run a match_arms experiment on a tag without the dashboard.

Normally an arms experiment runs from the master dashboard: create a
match_arms task, whose params define the arms, the shared opponent and the
number of game pairs, and attach arms slots on as many machines as should
play. This CLI plays every round in one process, for headless runs and
debugging: it runs the dashboard's dispatch tick (match_eval/arms_dispatch.py)
over a local slot of its own and plays each round that assigns, until every
arm is measured. Results land in the tag's dashboard.db either way, so the
dashboard's Arms tab shows them.

The workload flags are generated from its params dataclass (MatchArmsParams),
so they always match the dashboard's task form.

Usage:
    ./py/scripts/match_arms/run.py -t sweep1 --threads 8 \
        --arms "k5=--type=neural-sim --model=m.onnx --sim-top-k=5; ..." \
        --opponent "--type=sim"
"""

import argparse
import socket
import sys

from cloud.sinks import LocalSink
from scribblez import workloads
from scribblez.dashboard.slot_files import LocalSlotFiles
from scribblez.match_eval import arms, arms_dispatch
from scribblez.paths import add_mount_root_argument
from scribblez.workloads.base import WorkerContext
from scribblez.workloads.worker import WorkerStats
from util.argparse_ext import ArgumentDefaultsHelpFormatter


def main() -> int:
    spec = workloads.get("match_arms")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "-t", "--tag", required=True, help="Tag to run under; its directory holds all outputs."
    )
    p.add_argument("--threads", type=int, default=8, help="Game threads per match round.")
    spec.add_cli_arguments(p)
    add_mount_root_argument(p)
    args = p.parse_args()
    params = spec.params_from_args(args)

    role = spec.role("arms")
    sink = LocalSink(spec.data_dir(args.tag, args.mount_root))
    ctx = WorkerContext(
        spec=spec,
        role=role,
        tag=args.tag,
        params=params,
        worker_id=f"cli-{socket.gethostname()}",
        threads=args.threads,
        max_cycles=0,
        sink=sink,
        mount_root=args.mount_root,
    )
    paths = ctx.tag_paths()
    slot = LocalSlotFiles(ctx.worker_id, paths.root)
    stats_rec = WorkerStats(ctx)
    while arms_dispatch.tick(spec, paths, params, [slot]):
        # The lone slot holds the first round owed: a round it played is
        # recorded by the tick, which reads its delivery here at once.
        assigned = arms.assigned_round(paths.match_inbox_dir(ctx.worker_id))
        assert assigned is not None, "the tick left this process's slot nothing to play"
        arms.play_assigned(ctx, stats_rec, *assigned)
    return 0


if __name__ == "__main__":
    sys.exit(main())
