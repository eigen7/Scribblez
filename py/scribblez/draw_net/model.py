"""The draw network's model: the value network's trunk (value_net/model.py)
over a draw's context, which is a value network row from the drawer's side
with the opponent's whole rack in place of their leave
(engine training/draw_value_task.h), and a head that rates each draw from
the trunk's pooled features and the drawn tiles. The trunk runs once per
context and the head once per draw, so `rate` scores the actual draw and
every sample of one refill in one pass. Its output is the logit of the
drawer's expected result, P(W) + P(D)/2.

Two options, each measured against the plain head
(docs/plans/deep_bot_luck_correction.md, phase 2a):
- `residual`: the head learns a correction to the baseline's rating
  (draw_net/baseline.py), whose logit the caller passes in; the head's last
  layer starts at zero, so a new model rates as the baseline does.
- `tile_tokens` (transformer trunk only): each drawn tile also reads its
  kind's register token from the trunk's final layer, which carries that
  tile's role in this position, so a draw's representation depends on the
  board and not on its tiles alone.

A new model starts from a value network's trunk (`from_value_net`), which
already reads these contexts."""

from dataclasses import dataclass

import torch
import torch.nn as nn

from scribblez.supply_registers import TILE_COUNTS
from scribblez.trunk_arms import TRUNK_TRANSFORMER
from scribblez.value_net.model import (
    BOARD_CELLS,
    ConvTrunk,
    TransformerTrunk,
    ValueNetModel,
    ValueNetShape,
    scalar_features,
)

HEAD_WIDTH = 128
TILE_KINDS = len(TILE_COUNTS)
RACK_SIZE = 7


@dataclass
class Context:
    """What the head reads of a batch of contexts."""

    pooled: torch.Tensor  # (B, head width)
    tiles: torch.Tensor | None  # (B, TILE_KINDS, head width), with tile_tokens


class DrawValueModel(nn.Module):
    def __init__(
        self,
        shape: ValueNetShape,
        head_width: int = HEAD_WIDTH,
        residual: bool = False,
        tile_tokens: bool = False,
    ):
        super().__init__()
        self.shape = shape
        self.residual = residual
        self.tile_tokens = tile_tokens and shape.trunk == TRUNK_TRANSFORMER
        self.register_buffer(
            "tile_counts", torch.tensor(TILE_COUNTS, dtype=torch.float32), persistent=False
        )
        trunk_cls = TransformerTrunk if shape.trunk == TRUNK_TRANSFORMER else ConvTrunk
        self.trunk = trunk_cls(shape)
        self.context = nn.Linear(3 * shape.width, head_width)
        self.draw = nn.Linear(TILE_KINDS, head_width)
        if self.tile_tokens:
            self.tile_proj = nn.Linear(shape.width, head_width)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(head_width, head_width),
            nn.ReLU(),
            nn.Linear(head_width, 1),
        )
        if residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    @classmethod
    def from_value_net(cls, value_net: ValueNetModel, **options) -> "DrawValueModel":
        """A draw network whose trunk is `value_net`'s, its head new."""
        model = cls(value_net.shape, **options)
        model.trunk.load_state_dict(value_net.trunk.state_dict())
        return model

    def load_value_trunk(self, value_net_weights: dict):
        """Take the trunk of a value network's state dict `value_net_weights`,
        which must have this model's shape."""
        prefix = "trunk."
        trunk = {
            k.removeprefix(prefix): v for k, v in value_net_weights.items() if k.startswith(prefix)
        }
        self.trunk.load_state_dict(trunk)

    def context_features(self, input_spatial: torch.Tensor, input_scalar: torch.Tensor) -> Context:
        features = scalar_features(input_scalar, self.tile_counts)
        if not self.tile_tokens:
            _, pooled = self.trunk(input_spatial, features)
            return Context(self.context(pooled), None)
        x = self.trunk.tokens(input_spatial, features)
        cells = x[:, :BOARD_CELLS]
        pooled = torch.cat([cells.mean(dim=1), cells.max(dim=1).values, x[:, -1]], dim=1)
        tiles = self.tile_proj(x[:, BOARD_CELLS : BOARD_CELLS + TILE_KINDS])
        return Context(self.context(pooled), tiles)

    def rate(
        self, context: Context, draws: torch.Tensor, base: torch.Tensor | None = None
    ) -> torch.Tensor:
        """(B, M) logits of `draws` (B, M, TILE_KINDS counts) under each of
        `context`'s rows; a residual model adds them to `base`, the baseline's
        (B, M) logits."""
        hidden = context.pooled[:, None, :] + self.draw(draws / self.tile_counts)
        if context.tiles is not None:
            hidden = hidden + torch.einsum("bmk,bkh->bmh", draws, context.tiles) / RACK_SIZE
        logits = self.head(hidden)[..., 0]
        return logits + base if self.residual else logits

    def forward(
        self,
        input_spatial: torch.Tensor,
        input_scalar: torch.Tensor,
        input_draw: torch.Tensor,
        base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """(B,) logits of each row's own draw; `base` (B,) for a residual model."""
        context = self.context_features(input_spatial, input_scalar)
        base = None if base is None else base[:, None]
        return self.rate(context, input_draw[:, None, :], base)[:, 0]
