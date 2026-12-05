"""The luck correction's baseline rating (engine sim/win_table_draw_luck.h) in
numpy, for whole batches of draws, so a draw network can start from it
(draw_net/model.py): a rack's static value by HastyBot's leave values (its own
up to 6 tiles; for 7, the mean over its 6-tile sub-leaves), and Macondo's win
table at the drawer's lead plus that value, and at the tiles the drawer
cannot see after the draw.

Leaves are found by a multiset hash: a rack's key is the sum, modulo 2**64,
of a random 64-bit weight per tile it holds, so a sub-leaf's key is the
rack's less one tile's weight, and a batch of racks looks up as one sorted
search. Construction refuses a table with a colliding key."""

import numpy as np

from scribblez import ffi
from scribblez.rack_inference.win_table import MACONDO_WIN_TABLE

TILE_KINDS = 27
RACK_SIZE = 7
_HASH_SEED = 20261204
# A draw_value row's per-tile blocks in its context's scalars (engine
# encoding/value_net_input_encoder.h): the drawer's leave, and the tiles it
# cannot see before the draw.
_MY_LEAVE0, _UNSEEN0 = 0, 2 * TILE_KINDS
# Keeps a logit finite at a certain rating; the engine's kRatingClamp
# (sim/win_table_draw_luck.cpp).
RATING_CLAMP = 1e-4


def logit(p: np.ndarray) -> np.ndarray:
    """The logit of probabilities `p`, clamped as the engine's rater clamps
    the logits it serves a draw network."""
    p = np.clip(p, RATING_CLAMP, 1 - RATING_CLAMP)
    return np.log(p / (1 - p))


class Baseline:
    def __init__(self):
        arrays = ffi.LeaveValueArrays()
        self._weights = np.random.default_rng(_HASH_SEED).integers(
            1, np.iinfo(np.int64).max, size=TILE_KINDS, dtype=np.uint64
        )
        keys, values = [], []
        for k in range(1, arrays.max_length + 1):
            codes, v = arrays.of_length(k)
            letters = codes.astype(np.int64) // arrays.copies_per_tile
            keys.append(self._weights[letters].sum(axis=0, dtype=np.uint64))
            values.append(v)
        keys, values = np.concatenate(keys), np.concatenate(values)
        order = np.argsort(keys)
        self._keys, self._values = keys[order], values[order]
        if (np.diff(self._keys) == 0).any():
            raise ValueError("leave hash collision")

    def _key(self, counts: np.ndarray) -> np.ndarray:
        return (counts.astype(np.uint64) * self._weights).sum(axis=-1, dtype=np.uint64)

    def _lookup(self, keys: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(self._keys, keys), 0, len(self._keys) - 1)
        if not (self._keys[idx] == keys).all():
            raise KeyError("a leave the table does not hold")
        return self._values[idx]

    def rack_value(self, counts: np.ndarray) -> np.ndarray:
        """(N,) the static value of each rack of `counts` (N, TILE_KINDS)."""
        counts = counts.astype(np.int64)
        size = counts.sum(axis=1)
        out = np.zeros(len(counts), dtype=np.float64)
        short = (size > 0) & (size < RACK_SIZE)
        if short.any():
            out[short] = self._lookup(self._key(counts[short]))
        full = size == RACK_SIZE
        if full.any():
            c = counts[full]
            sub_keys = self._key(c)[:, None] - self._weights[None, :]  # one tile less, mod 2**64
            held = c > 0
            values = np.zeros(c.shape, dtype=np.float64)
            values[held] = self._lookup(sub_keys[held])
            out[full] = (values * c).sum(axis=1) / RACK_SIZE
        return out

    def win_prob(self, spread: np.ndarray, racks: np.ndarray, unseen: np.ndarray) -> np.ndarray:
        """(N,) the drawer's win probability: Macondo's table at `spread` plus
        each of `racks`' (N, TILE_KINDS) value, rounded, and `unseen` tiles."""
        features = np.zeros(len(racks), dtype=ffi.struct_dtype("WinTableFeature"))
        features["spread"] = spread + np.rint(self.rack_value(racks))
        features["tiles_unseen"] = unseen
        return ffi.win_table_eval(MACONDO_WIN_TABLE, features, macondo_format=True)

    def draw_probs(self, batch: dict, draws: np.ndarray) -> np.ndarray:
        """(B, M) the drawer's win probability after each of `draws` (B, M,
        TILE_KINDS counts) in each context of `batch`, a batch of the
        draw_value task's rows: the leave plus the draw, at the drawer's lead,
        with the draw's tiles no longer unseen."""
        scalar = batch["input_scalar"].numpy()
        leave = scalar[:, _MY_LEAVE0 : _MY_LEAVE0 + TILE_KINDS]
        unseen = scalar[:, _UNSEEN0 : _UNSEEN0 + TILE_KINDS].sum(axis=1)
        b, m = draws.shape[:2]
        racks = (leave[:, None, :] + draws).reshape(b * m, TILE_KINDS)
        spread = np.repeat(batch["spread"].numpy()[:, 0], m)
        after = np.repeat(unseen, m) - draws.sum(axis=2).reshape(-1)
        return self.win_prob(spread, racks, after).reshape(b, m)
