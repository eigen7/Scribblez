"""The value network's held-out read, beside the win table's on the same rows.

The win table is what SubtreeBot's sims valued a leaf with (docs/plans/
subtree_bot.md, "The leaf: a win table"), so it is the baseline the model has
to beat. Both are scored by the log loss of the mover's expected score (a win 1,
a draw 1/2) against the outcome, overall, by pool size, and apart on the rows
whose two refills empty the bag, where the rest of the game is an endgame the
self-play solved. The model's
three-way WLD cross-entropy and its score-differential error are recorded too,
and the per-square heads' reads over the rows' empty squares: the ownership
cross-entropy, the points mean's RMSE in points, and the ratio of the
predicted points variance to the realized squared error (1 when calibrated).
The end-of-game heads get the same reads over the rows whose game reached its
end: the going-out cross-entropy, overall and by pool size, and the
end-of-game points' RMSE and variance ratio.

The table reads the leaf as the side to move (the opponent, who replies next)
sees it once both refills are drawn: their spread plus their leave's static
value, and the tiles they cannot see, the bag plus the mover's rack. That is
the cell the table was fitted on for the same position in the game
(sim/win_table_feature.cpp).
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from scribblez import ffi
from scribblez.value_net.model import FILLED, LAYOUT, POINTS_SCALE, UNLABELLED

RACK_SIZE = 7
SCORE_DIFF_SCALE = 100.0  # the row's score differential scale (input_encoder.h)
# Pool-size bands the log loss is broken down by: (name, lowest, highest).
POOL_BANDS = (("0_20", 0, 20), ("21_40", 21, 40), ("41_60", 41, 60), ("61_100", 61, 100))
# The bag splits it is broken down by too: (name, whether both refills empty
# the bag).
BAG_SPLITS = (("bag_empty", True), ("bag_left", False))
EPS = 1e-6


def _block_size(scalar: np.ndarray, offset: str) -> np.ndarray:
    """Per row, the tiles in the per-tile block that starts at LAYOUT[offset]."""
    return scalar[:, LAYOUT[offset] : LAYOUT[offset] + 27].sum(axis=1).round().astype(np.int64)


def _seat_sizes(scalar: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(my leave, the opponent's, the pool) sizes per row. The opponent's is
    the length slot, which belief mode keeps exact where its expected counts
    are not; the pool is the unseen tiles less it."""
    opp = np.rint(scalar[:, LAYOUT["opp_leave_length"]] * RACK_SIZE).astype(np.int64)
    return _block_size(scalar, "my_leave0"), opp, _block_size(scalar, "unseen0") - opp


def refills_empty_bag(scalar: np.ndarray) -> np.ndarray:
    """Per row, whether the pool holds no more than both refills take."""
    my_size, opp_size, pool = _seat_sizes(scalar)
    return pool <= (RACK_SIZE - my_size) + (RACK_SIZE - opp_size)


def win_table_features(scalar: np.ndarray) -> np.ndarray:
    """(B, row scalars) -> WinTableFeature records from the side to move's view."""
    my_size, opp_size, pool = _seat_sizes(scalar)
    my_spread = np.rint(scalar[:, LAYOUT["score_diff"]] * SCORE_DIFF_SCALE)
    opp_value = (
        scalar[:, LAYOUT["opp_leave_value_mean"]].astype(np.float64) * LAYOUT["leave_value_scale"]
    )
    cell_spread = -my_spread + opp_value
    their_refill = np.minimum(RACK_SIZE - opp_size, pool)
    features = np.zeros(len(scalar), dtype=ffi.struct_dtype("WinTableFeature"))
    # std::lround: half away from zero.
    features["spread"] = np.sign(cell_spread) * np.floor(np.abs(cell_spread) + 0.5)
    features["tiles_unseen"] = pool - their_refill + my_size
    return features


def expected_score_logloss(expected: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Per-row log loss of an expected score in [0, 1] against the outcome
    (1, 1/2 or 0)."""
    e = np.clip(expected, EPS, 1 - EPS)
    return -(outcome * np.log(e) + (1 - outcome) * np.log(1 - e))


def _empty_sum(per_square: torch.Tensor, empty: torch.Tensor) -> np.ndarray:
    """Per row, the sum of (B, 15, 15) `per_square` over the empty squares."""
    return (per_square * empty).sum(dim=(1, 2)).numpy()


def _square_sums(out: dict, raw: dict) -> dict[str, np.ndarray]:
    """Per row, the per-square heads' sums over its empty squares: the
    ownership NLL, the points mean's squared error and the predicted variance
    (both in points squared), and the count of empty squares."""
    fate = raw["ownership"].long()
    empty = fate != FILLED
    log_probs = torch.log_softmax(out["ownership"].float().cpu(), dim=1)
    nll = -log_probs.gather(1, fate.clamp(min=0)[:, None])[:, 0]
    mean, var = out["square_points"].float().cpu().unbind(dim=1)
    sq_err = (mean * POINTS_SCALE - raw["square_points"]) ** 2
    return {
        "own_nll_sum": _empty_sum(nll, empty),
        "points_sq_err_sum": _empty_sum(sq_err, empty),
        "points_var_sum": _empty_sum(var * POINTS_SCALE**2, empty),
        "empty_squares": empty.sum(dim=(1, 2)).numpy(),
    }


def _end_rows(out: dict, raw: dict) -> dict[str, np.ndarray]:
    """Per row, the end-of-game heads' reads, zero for a row whose game was
    cut short: the going-out NLL, the end points' squared error and predicted
    variance (in points squared), and whether the row is labelled."""
    label = raw["going_out"][:, 0].long()
    labelled = (label != UNLABELLED).float()
    log_probs = torch.log_softmax(out["going_out"].float().cpu(), dim=1)
    nll = -log_probs.gather(1, label.clamp(min=0)[:, None])[:, 0]
    mean, var = out["end_points"].float().cpu().unbind(dim=1)
    sq_err = (mean * POINTS_SCALE - raw["end_points"][:, 0]) ** 2
    return {
        "going_out_nll": (nll * labelled).numpy(),
        "end_sq_err": (sq_err * labelled).numpy(),
        "end_var": (var * POINTS_SCALE**2 * labelled).numpy(),
        "end_labelled": labelled.numpy(),
    }


def _model_rows(model, raw: dict, device) -> dict[str, np.ndarray]:
    out = model(raw["input_spatial"].to(device), raw["input_scalar"].to(device))
    probs = torch.softmax(out["wld"].float(), dim=1).cpu().numpy()
    wld = raw["wld"].numpy()
    return {
        "expected": probs[:, 0] + 0.5 * probs[:, 1],
        "wld_nll": -np.log(np.clip((probs * wld).sum(axis=1), EPS, 1.0)),
        "sd_error": np.abs(
            out["score_diff"][:, 0].float().cpu().numpy() - raw["score_diff"][:, 0].numpy()
        ),
        "outcome": wld[:, 0] + 0.5 * wld[:, 1],
        "luck": raw["luck"].numpy()[:, 0],
        "luck_network": raw["luck_network"].numpy()[:, 0],
        "pool": _seat_sizes(raw["input_scalar"].numpy())[2],
        "bag_empty": refills_empty_bag(raw["input_scalar"].numpy()),
        "features": win_table_features(raw["input_scalar"].numpy()),
        **_square_sums(out, raw),
        **_end_rows(out, raw),
    }


def _table_expected(path: Path, features: np.ndarray, macondo_format: bool) -> np.ndarray:
    """The mover's expected score under the table: 1 - the side to move's."""
    return 1.0 - ffi.win_table_eval(path, features, macondo_format=macondo_format)


@torch.no_grad()
def evaluate(
    model, batches: Iterable[dict], device, win_table: Path | None, macondo_table: Path
) -> dict[str, float]:
    """The held-out metrics over every row of `batches`: the model's, the
    fitted `win_table`'s when there is one, and Macondo's table's."""
    model.eval()
    parts: dict[str, list[np.ndarray]] = {}
    for raw in batches:
        for key, value in _model_rows(model, raw, device).items():
            parts.setdefault(key, []).append(value)
    rows = {k: np.concatenate(v) for k, v in parts.items()}
    expected = {"model": rows["expected"]}
    if win_table is not None:
        expected["wintable"] = _table_expected(win_table, rows["features"], macondo_format=False)
    expected["wintable_macondo"] = _table_expected(
        macondo_table, rows["features"], macondo_format=True
    )
    return eval_metrics(rows, expected)


def _row_subsets(rows: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """The named row subsets the reads are broken down by: each pool band
    (`pool_<band>`), then each bag split."""
    pool = rows["pool"]
    out = [(f"pool_{band}", (pool >= lo) & (pool <= hi)) for band, lo, hi in POOL_BANDS]
    out += [(name, rows["bag_empty"] == empty) for name, empty in BAG_SPLITS]
    return out


def luck_metrics(rows: dict[str, np.ndarray]) -> dict[str, float]:
    """Where the rows read luck (the .luck sidecars, data/luck_log.h): the
    expected-score target's variance, raw and corrected at full weight, and the
    model's squared error against each. The corrected error is lower by the
    noise variance the correction removes, as the luck is uncorrelated with
    the model's error, and the raw error bounds the noise variance from above,
    so the two errors' relative gap, `eval_luck_noise_cut_min`, is a lower
    bound on the share of the targets' noise the correction removes.
    Empty for rows without luck."""
    luck = rows["luck"]
    if not luck.any():
        return {}
    outcome, expected = rows["outcome"], rows["expected"]
    corrected = outcome - luck
    raw_err = float(np.mean((expected - outcome) ** 2))
    luck_err = float(np.mean((expected - corrected) ** 2))
    return {
        "eval_target_var_raw": float(outcome.var()),
        "eval_target_var_luck": float(corrected.var()),
        "eval_model_mse_raw": raw_err,
        "eval_model_mse_luck": luck_err,
        "eval_luck_noise_cut_min": (raw_err - luck_err) / max(raw_err, 1e-9),
    }


def luck_reads(rows: dict[str, np.ndarray]) -> dict[str, float]:
    """luck_metrics by the baseline's luck, and where the rows read the draw
    network's too, its corrected reads with the suffix `_network`."""
    out = luck_metrics(rows)
    if (rows["luck_network"] != rows["luck"]).any():
        network = luck_metrics(rows | {"luck": rows["luck_network"]})
        out |= {f"{k}_network": v for k, v in network.items() if "luck" in k}
    return out


def eval_metrics(rows: dict[str, np.ndarray], expected: dict[str, np.ndarray]) -> dict[str, float]:
    squares = max(float(rows["empty_squares"].sum()), 1.0)
    sq_err = float(rows["points_sq_err_sum"].sum())
    labelled = rows["end_labelled"] > 0
    ends = max(float(labelled.sum()), 1.0)
    end_sq_err = float(rows["end_sq_err"].sum())
    m = {
        "eval_wld_nll": float(rows["wld_nll"].mean()),
        "eval_sd_mean_mae": float(rows["sd_error"].mean()),
        "eval_ownership_nll": float(rows["own_nll_sum"].sum()) / squares,
        "eval_points_rmse": (sq_err / squares) ** 0.5,
        "eval_points_var_ratio": float(rows["points_var_sum"].sum()) / max(sq_err, 1e-9),
        "eval_going_out_nll": float(rows["going_out_nll"].sum()) / ends,
        "eval_end_points_rmse": (end_sq_err / ends) ** 0.5,
        "eval_end_points_var_ratio": float(rows["end_var"].sum()) / max(end_sq_err, 1e-9),
    }
    m |= luck_reads(rows)
    subsets = _row_subsets(rows)
    for subset, sel in subsets:
        if (labelled & sel).any():
            m[f"eval_going_out_nll_{subset}"] = float(rows["going_out_nll"][labelled & sel].mean())
    for name, e in expected.items():
        loss = expected_score_logloss(e, rows["outcome"])
        m[f"eval_{name}_logloss"] = float(loss.mean())
        for subset, sel in subsets:
            if sel.any():
                m[f"eval_{name}_logloss_{subset}"] = float(loss[sel].mean())
    return m
