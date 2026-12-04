"""The draw network's model: the value network's trunk (value_net/model.py)
over a draw's context, which is a value network row from the drawer's side
with the opponent's whole rack in place of their leave
(engine training/draw_value_task.h), and a head that rates each draw from
the trunk's pooled features and the drawn tiles' counts. The trunk runs once
per context and the head once per draw, so `rate` scores the actual draw and
every sample of one refill in one pass. Its output is the logit of the
drawer's expected result, P(W) + P(D)/2.

A new model starts from a value network's trunk (`from_value_net`), which
already reads these contexts."""

import torch
import torch.nn as nn

from scribblez.supply_registers import TILE_COUNTS
from scribblez.trunk_arms import TRUNK_TRANSFORMER
from scribblez.value_net.model import (
    ConvTrunk,
    TransformerTrunk,
    ValueNetModel,
    ValueNetShape,
    scalar_features,
)

HEAD_WIDTH = 128
TILE_KINDS = len(TILE_COUNTS)


class DrawValueModel(nn.Module):
    def __init__(self, shape: ValueNetShape, head_width: int = HEAD_WIDTH):
        super().__init__()
        self.shape = shape
        self.register_buffer(
            "tile_counts", torch.tensor(TILE_COUNTS, dtype=torch.float32), persistent=False
        )
        trunk_cls = TransformerTrunk if shape.trunk == TRUNK_TRANSFORMER else ConvTrunk
        self.trunk = trunk_cls(shape)
        self.context = nn.Linear(3 * shape.width, head_width)
        self.draw = nn.Linear(TILE_KINDS, head_width)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(head_width, head_width),
            nn.ReLU(),
            nn.Linear(head_width, 1),
        )

    @classmethod
    def from_value_net(cls, value_net: ValueNetModel) -> "DrawValueModel":
        """A draw network whose trunk is `value_net`'s, its head new."""
        model = cls(value_net.shape)
        model.trunk.load_state_dict(value_net.trunk.state_dict())
        return model

    def context_features(
        self, input_spatial: torch.Tensor, input_scalar: torch.Tensor
    ) -> torch.Tensor:
        """(B, head width): what the head reads of each context."""
        _, pooled = self.trunk(input_spatial, scalar_features(input_scalar, self.tile_counts))
        return self.context(pooled)

    def rate(self, context: torch.Tensor, draws: torch.Tensor) -> torch.Tensor:
        """(B, M) logits of `draws` (B, M, TILE_KINDS counts) under each of
        `context`'s rows (context_features)."""
        hidden = context[:, None, :] + self.draw(draws / self.tile_counts)
        return self.head(hidden)[..., 0]

    def forward(
        self, input_spatial: torch.Tensor, input_scalar: torch.Tensor, input_draw: torch.Tensor
    ) -> torch.Tensor:
        """(B,) logits of each row's own draw."""
        context = self.context_features(input_spatial, input_scalar)
        return self.rate(context, input_draw[:, None, :])[:, 0]
