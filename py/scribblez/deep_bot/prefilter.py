"""The prefilter research's data (docs/plans/deep_bot.md, "The prefilter as
research"), from the .prefilter sidecars DeepBot's greedy turns make (engine
data/prefilter_log.h): one record per turn whose every legal move the leaf
valued, holding A, the static equity rank of the leaf's best, the bag B, and
at each of a few cutoffs K how far the leaf's best within static equity's
top K falls short of the overall best.

The trainer summarizes each generation it trains on into
- its generation record, as scalars the dashboard charts (`metrics`): per K,
  the share of turns whose best is outside the top K, and the mean shortfall;
- prefilter/gen_<g>.json under the tag (`summary`): the count of turns at each
  (A, B), and per K the shortfalls' sum, sum of squares, maximum and
  histogram (SHORTFALL_EDGES);

and keeps the generation's misses: every chunk with a turn whose best is
outside static equity's top `keep_k`, under data/prefilter_misses/gen_<g>/,
which the window's eviction never touches. A chunk keeps what rebuilding its
rows needs (KEPT_SUFFIXES), the inputs being rebuilt by replay, and its
.belief header names the release that played it, so a later leaf or stump can
be scored on it; the bulky .labels stay behind. Misses are common (about 6% of
greedy turns at K = 10), so nearly every chunk has one.
"""

import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from scribblez.ffi import format_layout, struct_dtype

SUFFIX = ".prefilter"
SUMMARY_DIR = "prefilter"
MISSES_DIR = "prefilter_misses"
# The shortfall histogram's bin edges, in win probability: a miss by 0.001
# costs nothing, one by 0.1 is a blunder.
SHORTFALL_EDGES = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
# What a kept chunk keeps: the .slog and the sidecars its rows read.
KEPT_SUFFIXES = (".slog", ".forgone", ".belief", SUFFIX)


def ks() -> list[int]:
    """The cutoffs a record's shortfalls are at."""
    return list(format_layout()["constants"]["prefilter"]["ks"])


def read(path: Path) -> np.ndarray:
    """The entries of the .prefilter file at `path`, a structured array of
    PrefilterEntry."""
    header = struct_dtype("PrefilterFileHeader")
    head = np.frombuffer(path.read_bytes(), dtype=header, count=1)[0]
    constants = format_layout()["constants"]["prefilter"]
    if head["magic"] != constants["magic"] or head["version"] != constants["version"]:
        raise ValueError(f"{path}: not a version {constants['version']} .prefilter")
    return np.frombuffer(
        path.read_bytes(), dtype=struct_dtype("PrefilterEntry"), offset=header.itemsize
    )


def entries(gen_dir: Path) -> np.ndarray:
    """Every entry of the generation's chunks."""
    parts = [read(p) for p in sorted(gen_dir.glob(f"*{SUFFIX}"))]
    return np.concatenate(parts) if parts else np.empty(0, dtype=struct_dtype("PrefilterEntry"))


def summary(e: np.ndarray) -> dict:
    """The generation's full tables: turns at each (A, B), and per K the
    shortfalls' moments and histogram."""
    cuts = ks()
    counts = Counter(zip(e["best_rank"].tolist(), e["bag"].tolist(), strict=True))
    shortfall = {}
    for i, k in enumerate(cuts):
        s = e["shortfall"][:, i].astype(np.float64) if len(e) else np.empty(0)
        hist, _ = np.histogram(s, bins=SHORTFALL_EDGES)
        shortfall[str(k)] = {
            "misses": int((e["best_rank"] > k).sum()),
            "sum": float(s.sum()),
            "sum_sq": float((s**2).sum()),
            "max": float(s.max(initial=0.0)),
            "hist": hist.tolist(),
        }
    return {
        "turns": len(e),
        "ks": cuts,
        "shortfall_edges": list(SHORTFALL_EDGES),
        "counts": [[a, b, n] for (a, b), n in sorted(counts.items())],
        "shortfall": shortfall,
    }


def metrics(s: dict) -> dict[str, float]:
    """The generation record's scalars of summary `s`: per K, the share of
    turns whose best is outside the top K and the mean shortfall."""
    out: dict[str, float] = {"prefilter_turns": float(s["turns"])}
    n = max(s["turns"], 1)
    for k, row in s["shortfall"].items():
        out[f"prefilter_miss_k{k}"] = row["misses"] / n
        out[f"prefilter_shortfall_k{k}"] = row["sum"] / n
    return out


def summary_rel(generation: int) -> str:
    return f"{SUMMARY_DIR}/gen_{generation:06d}.json"


def missed_chunks(gen_dir: Path, keep_k: int) -> list[Path]:
    """The generation's chunks with a turn whose best is outside static
    equity's top `keep_k`."""
    return [
        p.with_suffix(".slog")
        for p in sorted(gen_dir.glob(f"*{SUFFIX}"))
        if (read(p)["best_rank"] > keep_k).any()
    ]


def copy_misses(gen_dir: Path, keep_k: int, scratch_root: Path) -> Path:
    """Copies of the missed chunks' KEPT_SUFFIXES files in a fresh directory
    under `scratch_root`, for delivery (deliver_misses) once the generation
    may be gone."""
    scratch_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="prefilter_misses_", dir=scratch_root))
    for slog in missed_chunks(gen_dir, keep_k):
        for part in (slog.with_suffix(s) for s in KEPT_SUFFIXES):
            if part.exists():
                shutil.copy2(part, out / part.name)
    return out


def deliver_misses(sink, copies: Path, generation: int):
    """Deliver copy_misses' files under data/prefilter_misses/gen_<g>/, each
    chunk's sidecars before its .slog, and remove the copies."""
    files = sorted(copies.iterdir(), key=lambda p: (p.stem, p.suffix == ".slog"))
    for f in files:
        sink.deliver(f, f"{MISSES_DIR}/gen_{generation:06d}/{f.name}")
    shutil.rmtree(copies, ignore_errors=True)
