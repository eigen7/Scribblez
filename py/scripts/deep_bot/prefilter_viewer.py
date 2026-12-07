#!/usr/bin/env python3
"""Browse a deep_bot tag's prefilter misses in the browser.

A miss is a test turn whose value network's best move ranked outside static
equity's top K (the tag's prefilter_keep_k). The viewer shows one at a time:
the value network's best moves outside the top K, listed above the top K, each
with its equity rank, score, equity and win value, and the selected moves
previewed on the board. Each turn is valued again on the release that played
it (GPU, a few seconds a release), so --count bounds the work. The left and
right arrow keys step through the misses; up and down step through a list.

Usage:
    ./py/scripts/deep_bot/prefilter_viewer.py --tag mse-net-1
    ./py/scripts/deep_bot/prefilter_viewer.py --tag mse-net-1 --count 500 --save misses.json
    ./py/scripts/deep_bot/prefilter_viewer.py --load misses.json
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from scribblez.dashboard.tasks import read_params
from scribblez.deep_bot.prefilter_viewer import viewer_data
from scribblez.paths import add_mount_root_argument
from scribblez.survey_viewer_server import serve
from scribblez.workloads import deep_bot
from util.argparse_ext import ArgumentDefaultsHelpFormatter

TOOL = "prefilter"
DEFAULT_API_PORT = 8093
DEFAULT_DEV_PORT = 5183


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    p.add_argument("--tag", help="the deep_bot dashboard tag whose misses to browse")
    p.add_argument("--count", type=int, default=200, help="browse the newest this many misses")
    p.add_argument("--save", type=Path, help="also write the viewer's data here")
    p.add_argument("--load", type=Path, help="browse data --save wrote, in place of a --tag")
    p.add_argument("--threads", type=int, default=8, help="search_budget_tool's CPU threads")
    p.add_argument("--api-port", type=int, default=DEFAULT_API_PORT, help="data API server port")
    p.add_argument("--dev-port", type=int, default=DEFAULT_DEV_PORT, help="Vite dev server port")
    add_mount_root_argument(p)
    return p.parse_args()


def build(args: argparse.Namespace) -> dict:
    params = read_params(deep_bot.SPEC, args.tag, args.mount_root)
    if params is None:
        raise SystemExit(f"no deep_bot tag {args.tag!r}")
    paths = deep_bot.SPEC.paths(args.tag, args.mount_root)
    with tempfile.TemporaryDirectory(prefix="prefilter-viewer-") as work:
        return viewer_data(paths, params["prefilter_keep_k"], args.count, Path(work), args.threads)


def main() -> int:
    args = parse_args()
    if args.load:
        data = json.loads(args.load.read_text())
    elif args.tag:
        data = build(args)
    else:
        raise SystemExit("pass --tag or --load")
    if args.save:
        args.save.write_text(json.dumps(data))
    if not data["positions"]:
        print(f"tag {data['tag']} has no prefilter misses", file=sys.stderr)
        return 1
    banner = f"{len(data['positions'])} misses of {data['tag']}."
    return serve(data, args.api_port, args.dev_port, banner, TOOL, DEFAULT_DEV_PORT)


if __name__ == "__main__":
    sys.exit(main())
