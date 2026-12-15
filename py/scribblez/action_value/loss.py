"""The action-value network's loss and readings
(docs/plans/deep_bot_action_values.md, "The network" and "Phases").

The loss is ranked within each position: the KL divergence from the
teacher's softmax over the position's moves at `temperature` to the
student's, so the moves near the top carry it; plus the squared error of the
values of the moves within `top_margin` of the teacher's best; plus a small
squared error over every move, which keeps the values on the teacher's scale.
Every term reads only a row's valid slots.

The readings judge the student's pick by the teacher's values: agreement with
the teacher's best, and the shortfall of the student's best k (the teacher's
best less the best teacher value among them), which weighs a miss by its
cost. Static equity's shortfall is the baseline.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from scribblez.action_value.model import LAYOUT
from scribblez.value_net.model import LAYOUT as VALUE_LAYOUT

# The cutoffs the shortfall is read at.
KS = (1, 3, 5, 10)
_NEG = -1e9


@dataclass(frozen=True)
class LossConfig:
    temperature: float = 0.01
    top_margin: float = 0.02
    lambda_rank: float = 1.0
    lambda_top: float = 100.0
    lambda_all: float = 10.0


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp(min=1)


def losses(
    logits: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor, cfg: LossConfig
) -> dict[str, torch.Tensor]:
    """logits, teacher, valid: (B, S). The weighted total and each term."""
    logits = logits.float()
    mask = valid > 0
    value = torch.sigmoid(logits)
    target = F.softmax(torch.where(mask, teacher / cfg.temperature, _NEG), dim=1)
    log_student = F.log_softmax(torch.where(mask, value / cfg.temperature, _NEG), dim=1)
    log_target = torch.log(target.clamp(min=1e-30))
    rank = (target * (log_target - log_student) * mask).sum(dim=1).mean()
    best = torch.where(mask, teacher, _NEG).max(dim=1, keepdim=True).values
    near_top = (mask & (teacher >= best - cfg.top_margin)).float()
    sq = (value - teacher) ** 2
    top = _masked_mean(sq, near_top)
    every = _masked_mean(sq, mask.float())
    total = cfg.lambda_rank * rank + cfg.lambda_top * top + cfg.lambda_all * every
    return {"total": total, "rank": rank, "top": top, "all": every}


def static_equity(moves: torch.Tensor) -> torch.Tensor:
    """(B, S, move floats) -> (B, S): score plus leave value, in points."""
    score = moves[..., LAYOUT["score"]] * LAYOUT["score_scale"]
    leave = moves[..., LAYOUT["leave_value"]] * VALUE_LAYOUT["leave_value_scale"]
    return score + leave


def shortfalls(scores: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(B, S) each -> (B, len(KS)): per position, the teacher's best less the
    best teacher value among `scores`' top k valid moves."""
    mask = valid > 0
    ranked = torch.where(mask, scores, _NEG).argsort(dim=1, descending=True)
    by_rank = torch.gather(torch.where(mask, teacher, _NEG), 1, ranked)
    best = by_rank.max(dim=1).values
    k = min(KS[-1], by_rank.shape[1])
    running = by_rank[:, :k].cummax(dim=1).values
    cols = [running[:, min(n, k) - 1] for n in KS]
    return best.unsqueeze(1) - torch.stack(cols, dim=1)


def readings(
    logits: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor, moves: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Per position (B,): the student's agreement with the teacher's best,
    its and static equity's shortfall at each of KS, and the mean squared
    error of its values."""
    mask = valid > 0
    value = torch.sigmoid(logits.float())
    student = shortfalls(value, teacher, valid)
    equity = shortfalls(static_equity(moves), teacher, valid)
    out = {"agree": (student[:, 0] == 0).float()}
    for i, k in enumerate(KS):
        out[f"shortfall_{k}"] = student[:, i]
        out[f"equity_shortfall_{k}"] = equity[:, i]
    sq = ((value - teacher) ** 2 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    out["mse"] = sq
    return out
