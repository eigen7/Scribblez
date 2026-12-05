"""The generate role shared by the generational-training workloads
(position_eval, rack_inference, value_net).

Generators know nothing about generations. Each cycle plays one .slog chunk of
self-play games into its own subdirectory of the worker's private work dir and
hands it to a background Deliverer, which moves it into the tag's staging area
by rename (on a remote worker, its own container's, from where the controller
collects it) while the next cycle starts. The generation scheduler then
assigns staged chunks to generations (scribblez/generational/scheduler.py).

Delivery runs off the generation path so that a slow sink never holds up the
next cycle. Each cycle gets its own subdirectory so its files never collide with a
chunk still waiting to be delivered.

play_game always runs with seed 0, which makes the binary seed itself from
std::random_device. Any deterministic seed partition across a fleet would risk
two workers playing the same games, so the corpus is deliberately not
reproducible.

A workload whose rows read per-.slog sidecars (rack_inference's .forgone)
passes a ChunkSidecar: each chunk gets its
sidecars written before delivery, and each sidecar is delivered just before
its .slog, so the scheduler never sees a .slog whose sidecars are not already
staged (scheduler.py).

A workload whose player could change while the tag runs drives
generate_cycles itself with a function that names each cycle's player and
sidecar writer.

The work dir is wiped on start. A crash mid-cycle can leave a truncated .slog,
so leftovers are never delivered; a restart loses at most the in-flight chunk
and any chunks still queued for delivery.
"""

import functools
import queue
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from scribblez.selfplay import hasty_player_spec, run_games
from scribblez.workloads.base import StatsSpec, WorkerContext
from scribblez.workloads.worker import WorkerStats, WorkerStopped

# The staging area under the tag's data/ dir.
STAGING_DIR = "staging"

# Games per generator cycle by default. play_game writes one .slog per 1000
# games (its kGamesPerFile), so a cycle of at most that many delivers exactly
# one chunk.
GAMES_PER_CHUNK = 1000

GENERATOR_STATS = StatsSpec(
    unit="games",
    phases={"gen_s": "self-play", "upload_s": "deliver"},
    background=frozenset({"upload_s"}),  # Deliverer's thread
)


def hasty_spec(params) -> str:
    """The HastyBot --player spec a tag's hasty_* params describe."""
    return hasty_player_spec(params.hasty_temperature, params.hasty_top_k, endgame=True)


class ChunkSidecar(NamedTuple):
    """The sidecars every chunk .slog needs: their file suffixes, and
    write(chunk_dir, threads), which writes each beside each .slog there."""

    suffixes: tuple[str, ...]
    write: Callable[[Path, int], None]


class Cycle(NamedTuple):
    """What one generator cycle plays: the --player spec of both seats;
    write(chunk_dir, threads), which writes the chunk's sidecars (None: there
    are none); and the draw network that also rates each refill's luck where
    luck is rated (None: the baseline alone)."""

    player_spec: str
    write_sidecars: Callable[[Path, int], None] | None = None
    luck_model: Path | None = None


def _deliver_chunk_dir(
    sink,
    worker_id: str,
    chunk_dir: Path,
    sidecar_suffixes: tuple[str, ...],
    optional_suffixes: tuple[str, ...] = (),
    dest: str = STAGING_DIR,
) -> tuple[int, int]:
    """Deliver every .slog in `chunk_dir` to `dest` under the data dir, with a
    -<worker_id> stem suffix for global uniqueness, each preceded by its
    `sidecar_suffixes` sidecars and those of its `optional_suffixes` sidecars
    it has. Returns (chunks, bytes)."""
    chunks, nbytes = 0, 0
    for f in sorted(chunk_dir.glob("*.slog")):
        optional = [s for s in optional_suffixes if f.with_suffix(s).exists()]
        for suffix in [*sidecar_suffixes, *optional, ".slog"]:
            nbytes += sink.deliver(f.with_suffix(suffix), f"{dest}/{f.stem}-{worker_id}{suffix}")
        chunks += 1
    return chunks, nbytes


class DeliveryResult(NamedTuple):
    """One cycle's contribution to the stats sample, complete only once its
    chunk has finished delivering."""

    gen_seconds: float
    upload_seconds: float
    chunks: int
    nbytes: int


class Deliverer:
    """Delivers finished self-play chunks on a background thread.

    The thread drains a FIFO queue of submitted chunk directories: it delivers
    each directory's .slog files through the sink, removes the directory, and
    posts a DeliveryResult. A single thread keeps deliveries serialized and
    finishing in submission order, so results come back in cycle order.

    A delivery failure stops the thread and is re-raised from the next
    `collect()` or `drain()`, so it fails the runner instead of vanishing in
    the background.
    """

    def __init__(
        self,
        sink,
        worker_id: str,
        sidecar_suffixes: tuple[str, ...] = (),
        optional_suffixes: tuple[str, ...] = (),
        side_dirs: tuple[str, ...] = (),
    ):
        self._sink = sink
        self._worker_id = worker_id
        self._sidecar_suffixes = sidecar_suffixes
        self._optional_suffixes = optional_suffixes
        self._side_dirs = side_dirs
        self._pending = queue.Queue()
        self._done = queue.Queue()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, chunk_dir: Path, gen_seconds: float):
        """Queue `chunk_dir` for delivery; returns immediately."""
        self._pending.put((chunk_dir, gen_seconds))

    def collect(self) -> list[DeliveryResult]:
        """Every delivery finished since the last call, in submission order.
        Non-blocking. Raises the background thread's failure, if it has hit
        one."""
        results = []
        while True:
            try:
                results.append(self._done.get_nowait())
            except queue.Empty:
                break
        if self._error is not None:
            raise self._error
        return results

    def drain(self) -> list[DeliveryResult]:
        """Block until every submitted chunk is delivered, then return what
        `collect` had not yet picked up. Call before the runner exits,
        including on SIGTERM, so nothing submitted is lost."""
        self._pending.put(None)
        self._thread.join()
        return self.collect()

    def _run(self):
        while True:
            item = self._pending.get()
            if item is None:
                return
            chunk_dir, gen_seconds = item
            try:
                t0 = time.monotonic()
                chunks, nbytes = _deliver_chunk_dir(
                    self._sink,
                    self._worker_id,
                    chunk_dir,
                    self._sidecar_suffixes,
                    self._optional_suffixes,
                )
                nbytes += self._deliver_side_dirs(chunk_dir)
                self._done.put(DeliveryResult(gen_seconds, time.monotonic() - t0, chunks, nbytes))
            except Exception as e:  # noqa: BLE001 -- re-raised by collect()/drain(), not lost
                self._error = e
                return
            finally:
                shutil.rmtree(chunk_dir, ignore_errors=True)

    def _deliver_side_dirs(self, chunk_dir: Path) -> int:
        """Deliver the .slog files of each of the chunk's side dirs, with
        their sidecars, to the same-named dir under the data dir rather than
        to staging; returns the bytes delivered."""
        nbytes = 0
        for side in self._side_dirs:
            if (chunk_dir / side).is_dir():
                nbytes += _deliver_chunk_dir(
                    self._sink,
                    self._worker_id,
                    chunk_dir / side,
                    self._sidecar_suffixes,
                    self._optional_suffixes,
                    dest=side,
                )[1]
        return nbytes


def _publish(stats: WorkerStats, results: list[DeliveryResult], games_per_chunk: int):
    for r in results:
        stats.cycle_done(
            {"gen_s": r.gen_seconds, "upload_s": r.upload_seconds},
            units=r.chunks * games_per_chunk,
            nbytes=r.nbytes,
        )
        print(f"delivered chunk: {r.chunks} chunk(s) of {games_per_chunk} games staged")


def run_generate(ctx: WorkerContext) -> int:
    """The generate-role runner for HastyBot self-play, in the information
    condition and with the random openings the tag's params name."""
    p = ctx.params
    return generate(ctx, hasty_spec(p), p.face_up_leaves, p.random_opening_mean)


def generate(
    ctx: WorkerContext,
    player_spec: str,
    face_up_leaves: bool,
    random_opening_mean: float,
    sidecar: ChunkSidecar | None = None,
    games_per_chunk: int = GAMES_PER_CHUNK,
) -> int:
    """Play `player_spec` in both seats, one chunk per cycle, delivered to
    staging in the background. `face_up_leaves` plays the variant in which
    retained tiles are public, and `random_opening_mean` opens games with
    random plies (selfplay.run_games). A workload whose model needs hidden
    leaves or policy-only games passes False or 0 rather than carrying a param
    it may not set. A `sidecar` is written for each chunk, on the cycle's
    clock, and delivered with it. A cycle plays `games_per_chunk` games (at
    most play_game's 1000 per file), smaller where a sidecar costs far more
    per game than the game itself."""
    write = sidecar.write if sidecar is not None else None
    return generate_cycles(
        ctx,
        functools.partial(Cycle, player_spec, write),
        sidecar.suffixes if sidecar is not None else (),
        face_up_leaves,
        random_opening_mean,
        games_per_chunk,
    )


def generate_cycles(
    ctx: WorkerContext,
    next_cycle: Callable[[], Cycle],
    sidecar_suffixes: tuple[str, ...],
    face_up_leaves: bool,
    random_opening_mean: float,
    games_per_chunk: int = GAMES_PER_CHUNK,
    optional_suffixes: tuple[str, ...] = (),
    side_dirs: tuple[str, ...] = (),
    luck_samples: int = 0,
) -> int:
    """`generate` with each cycle's player and sidecar writer asked of
    `next_cycle` as the cycle starts. Every chunk carries `sidecar_suffixes`,
    whichever cycle wrote it, and those of `optional_suffixes` it has. The
    .slog files of a chunk's `side_dirs`, subdirectories play_game or the
    sidecar writer made, go with the same sidecars to the same-named dir under
    the data dir, outside the generations. `luck_samples` > 0 rates each
    refill's luck for the .luck sidecars (selfplay.run_games)."""
    if not 0 < games_per_chunk <= GAMES_PER_CHUNK:
        raise ValueError(f"games_per_chunk must be in 1..{GAMES_PER_CHUNK}, got {games_per_chunk}")
    p = ctx.params
    work_dir = ctx.tag_paths().work_dir(ctx.worker_id)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    stats = WorkerStats(ctx)
    print(f"worker {ctx.worker_id} ({ctx.sink.kind}): generating tag '{ctx.tag}' with {p}")

    deliverer = Deliverer(ctx.sink, ctx.worker_id, sidecar_suffixes, optional_suffixes, side_dirs)
    cycle = 0
    try:
        while ctx.max_cycles == 0 or cycle < ctx.max_cycles:
            cycle += 1
            chunk_dir = work_dir / f"cycle-{cycle}"
            chunk_dir.mkdir()
            t0 = time.monotonic()
            plan = next_cycle()
            rc = run_games(
                chunk_dir,
                num_games=games_per_chunk,
                threads=ctx.threads,
                player_spec=plan.player_spec,
                random_opening_mean=random_opening_mean,
                face_up_leaves=face_up_leaves,
                luck_samples=luck_samples,
                luck_model=plan.luck_model,
            )
            if rc != 0:
                _publish(stats, deliverer.drain(), games_per_chunk)
                return rc
            if plan.write_sidecars is not None:
                plan.write_sidecars(chunk_dir, ctx.threads)
            deliverer.submit(chunk_dir, time.monotonic() - t0)
            _publish(stats, deliverer.collect(), games_per_chunk)
            print(f"cycle {cycle}: chunk queued for delivery")
    except WorkerStopped:
        _publish(stats, deliverer.drain(), games_per_chunk)
        print("SIGTERM: drained pending deliveries; exiting (any in-flight chunk is discarded)")
        return 0
    _publish(stats, deliverer.drain(), games_per_chunk)
    return 0
