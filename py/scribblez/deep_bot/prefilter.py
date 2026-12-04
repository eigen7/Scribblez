"""The prefilter research's data (docs/plans/deep_bot.md, "The prefilter as
research"; docs/plans/deep_bot_cheap_self_play.md, "The prefilter dataset"),
from the .prefilter sidecars DeepBot's test turns make (engine
data/prefilter_log.h): one record per test turn, at which the value network
valued every legal move the blank rule kept, holding A, the static equity rank
of the value network's best, the bag B, and at each of a few cutoffs K how far
the value network's best within static equity's top K falls short of the
overall best.

The trainer summarizes each generation it trains on into
- its generation record, as scalars the dashboard charts (`metrics`): per K,
  the share of turns whose best is outside the top K, and the mean shortfall;
- prefilter/gen_<g>.json under the tag (`summary`): the count of turns at each
  (A, B), and per K the shortfalls' sum, sum of squares, maximum and
  histogram (SHORTFALL_EDGES), with how many turns were exploratory moves and
  the share of legal moves the value network valued.

The misses, the games whose best was outside DeepBot's --prefilter-keep-k,
are kept by the generators: the .slog writer writes them again under
prefilter_misses/ in the chunk (MISSES_DIR), and the generator delivers that
.slog with its sidecars to data/prefilter_misses/, which the window's
eviction never touches.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from scribblez.ffi import format_layout, struct_dtype

SUFFIX = ".prefilter"
SUMMARY_DIR = "prefilter"
# The engine's binlog::kPrefilterMissesDir: in a chunk, and under the data dir.
MISSES_DIR = "prefilter_misses"
# The shortfall histogram's bin edges, in win probability: a miss by 0.001
# costs nothing, one by 0.1 is a blunder.
SHORTFALL_EDGES = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0)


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
        "exploring_turns": int(e["exploring"].sum()),
        "valued_share": float(e["valued"].sum() / max(int(e["legal"].sum()), 1)),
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
