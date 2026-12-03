"""The .belief sidecars the leaf's belief-mode rows read
(engine/include/data/belief_log.h; docs/plans/deep_bot_belief_leaf.md, "The
belief sidecar"): one beside each .slog, under the leave inference model
named below for each workload.

deep_bot_leaf_eval's trainer writes them under the tag's pinned model, since
they need a GPU and that workload's generators have none: for each generation
of its window before training on it, after the .forgone sidecars the tool
reads (leave_inference/forgone.py), and for the held-out games, which also
store 16 of the opponent's leaves per turn as DeepBot draws them. deep_bot's
generators, which play DeepBot on a GPU, write their own chunks' instead,
under the release that played them (workloads/deep_bot.py). A directory
whose every .slog has its .belief is done: the tool writes each file
atomically, after the whole directory's .forgone sidecars.

A generation can arrive without them: the controller's durable copy is pulled
when the generation completes, so a home seeded from it lacks them, and they
are written again there.

Writing a generation's sidecars takes several times as long as training on it
(about 105 s against 35 s at 20,000 games, beside a generator on every core),
so SidecarWriter writes the next generation's in the background while the
trainer trains on the current one.
"""

import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from scribblez.leave_inference import forgone
from scribblez.paths import ENGINE_DIR
from scribblez.train_common import timed_print

SUFFIX = ".belief"
TOOL = ENGINE_DIR / "belief_sidecar_tool"
# The opponent's leaves the held-out sidecars store per turn: DeepBot's
# default match_opp_leaves.
HOLDOUT_DRAWS = 16


def write_sidecars(slog_dir: Path, leave_model: Path, threads: int, draws: int = 0):
    """Write a fresh sidecar beside every .slog in `slog_dir`, each storing
    `draws` leaves per turn. Raises subprocess.CalledProcessError if the tool
    fails."""
    cmd = [str(TOOL), "--slog-dir", str(slog_dir), "--leave-inference", str(leave_model)]
    cmd += ["--threads", str(threads), "--draws", str(draws)]
    subprocess.run(cmd, check=True)


def complete(slog_dir: Path) -> bool:
    """Whether every .slog in `slog_dir` has its .belief."""
    return all(p.with_suffix(SUFFIX).is_file() for p in slog_dir.glob("*.slog"))


def ensure_generation(gen_dir: Path, leave_model: Path, threads: int) -> bool:
    """Write the generation's .forgone and .belief sidecars unless it has them.
    Returns whether it wrote them."""
    if complete(gen_dir):
        return False
    forgone.write_sidecars(gen_dir, threads)
    write_sidecars(gen_dir, leave_model, threads)
    return True


def ensure_holdout(holdout_dir: Path, leave_model: Path, threads: int) -> bool:
    """Write the held-out set's .belief sidecars, with HOLDOUT_DRAWS leaves per
    turn, unless it has them; its .forgone sidecars are holdout.ensure's.
    Returns whether it wrote them."""
    if complete(holdout_dir):
        return False
    write_sidecars(holdout_dir, leave_model, threads, HOLDOUT_DRAWS)
    return True


class SidecarWriter:
    """ensure_generation for the trainer's generations: the window's in the
    foreground, and one generation ahead in the background."""

    def __init__(self, leave_model: Path, threads: int):
        self._leave_model = leave_model
        self._threads = threads
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sidecars")
        self._ahead: Future | None = None

    def ensure(self, window: list[Path]):
        """Write the sidecars each generation of `window` lacks, once the
        background write has finished. Re-raises the background write's
        failure."""
        if self._ahead is not None:
            ahead, self._ahead = self._ahead, None
            ahead.result()
        for gen_dir in window:
            self._write(gen_dir)

    def start_ahead(self, gen_dir: Path):
        """Start writing `gen_dir`'s sidecars in the background; the next
        ensure waits for them."""
        assert self._ahead is None, "a background write is already running"
        self._ahead = self._pool.submit(self._write, gen_dir)

    def close(self):
        """Stop without waiting; a sidecar half-written is never left, since
        the tools write each file atomically."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _write(self, gen_dir: Path):
        t0 = time.time()
        if ensure_generation(gen_dir, self._leave_model, self._threads):
            timed_print(f"wrote {gen_dir.name}'s sidecars in {time.time() - t0:.1f} s")
