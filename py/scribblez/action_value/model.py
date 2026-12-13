"""DeepBot's action-value network (docs/plans/deep_bot_action_values.md,
"The network"): one trunk pass over the position before a move, then a cheap
head per legal move, each move's value the value network's value of its
afterstate.

The input is the engine's action-value row (training/action_value_task.h):
the value network's row of the pre-move position, the mover's whole rack in
its leave's place, then up to a row's slots of moves, each
encoding/action_value_move_encoder.h's floats. The trunk is the value
network's (value_net/model.py), transformer or conv, and a new network starts
from a value network's trunk (`load_value_trunk`), which already reads these
rows.

The head builds a vector per move from the trunk's square features: a tile of
glyph `g` placed on square `q` adds `u(q) * a(g) + w(q) + b(g)`, an exchanged
tile `x(g)`; to the tiles' sum it adds projections of the move's leave
counts, its score, leave value and exchange flag, and the trunk's pooled
vector. `layers` attention layers then let each move's token read the
trunk's tokens (the token head): a transformer's every token, a conv tower's
squares. At 0 layers the move's value is a small network of the sum alone
(the factored head), which a move generator can evaluate as it enumerates
moves. The output is the value's logit; its sigmoid is the value.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from scribblez.ffi import format_layout
from scribblez.supply_registers import N_TILES, TILE_COUNTS
from scribblez.trunk_arms import TRUNK_TRANSFORMER
from scribblez.value_net.model import (
    BOARD_CELLS,
    MLP_RATIO,
    ConvTrunk,
    TransformerTrunk,
    ValueNetShape,
    scalar_features,
)
from scribblez.value_net.model import (
    LAYOUT as VALUE_LAYOUT,
)

LAYOUT = format_layout()["constants"]["action_value"]
RACK_SIZE = 7
# Glyph codes (game/glyph.h): 0 empty, 1-26 a natural letter, 27-52 a blank as
# a letter, 53 an undesignated blank (an exchanged one).
GLYPH_KINDS = 54
BLANK_GLYPH = 53
FIRST_BLANK_LETTER = 27
# Tile codes (game/tile.h): the letters 0-25, the blank 26.
BLANK_TILE = 26
MOVE_SCALARS = 3  # score, leave value, exchange flag


@dataclass(frozen=True)
class HeadShape:
    width: int = 64
    layers: int = 1  # 0: the factored head
    heads: int = 2


def move_columns(moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(B, S, move floats) -> each slot's squares (B, S, 7) long, -1 where
    none; glyph codes (B, S, 7) long; and scalars (B, S, MOVE_SCALARS)."""
    squares = moves[..., LAYOUT["square0"] : LAYOUT["square0"] + RACK_SIZE].long()
    # Clamped so that any row indexes in range: the export's check runs the
    # graph on random floats.
    squares = squares.clamp(-1, BOARD_CELLS - 1)
    glyphs = moves[..., LAYOUT["glyph0"] : LAYOUT["glyph0"] + RACK_SIZE].long()
    glyphs = glyphs.clamp(0, GLYPH_KINDS - 1)
    scalars = moves[..., LAYOUT["score"] : LAYOUT["exchange"] + 1]
    return squares, glyphs, scalars


def rack_tiles(glyphs: torch.Tensor) -> torch.Tensor:
    """The rack tile (Tile code) each glyph uses: its letter, or the blank."""
    return torch.where(glyphs >= FIRST_BLANK_LETTER, BLANK_TILE, glyphs - 1)


def leave_counts(rack: torch.Tensor, glyphs: torch.Tensor) -> torch.Tensor:
    """(B, N_TILES) rack counts and (B, S, 7) glyphs -> (B, S, N_TILES): each
    move's leave."""
    used = F.one_hot(rack_tiles(glyphs).clamp(min=0), N_TILES).to(rack.dtype)
    used = (used * (glyphs > 0).unsqueeze(-1).to(rack.dtype)).sum(dim=2)
    return rack.unsqueeze(1) - used


class MoveTokens(nn.Module):
    """Each move's vector from the trunk's tokens: the factored sum."""

    def __init__(self, trunk_width: int, head_width: int):
        super().__init__()
        c, d = trunk_width, head_width
        self.square_scale = nn.Linear(c, d)  # u
        self.square_shift = nn.Linear(c, d)  # w
        self.glyph_scale = nn.Embedding(GLYPH_KINDS, d)  # a
        self.glyph_shift = nn.Embedding(GLYPH_KINDS, d)  # b
        self.exchanged = nn.Embedding(GLYPH_KINDS, d)  # x
        self.leave = nn.Linear(2 * N_TILES, d)
        self.move_scalars = nn.Linear(MOVE_SCALARS, d)
        self.pooled = nn.Linear(3 * c, d)
        nn.init.normal_(self.glyph_scale.weight, mean=1.0, std=0.02)

    def forward(
        self,
        cells: torch.Tensor,
        pooled: torch.Tensor,
        rack: torch.Tensor,
        tile_counts: torch.Tensor,
        moves: torch.Tensor,
    ) -> torch.Tensor:
        """cells (B, 225, C), pooled (B, 3C), rack (B, N_TILES), moves
        (B, S, move floats) -> (B, S, D)."""
        squares, glyphs, scalars = move_columns(moves)
        b, s, _ = squares.shape
        placed = squares >= 0
        index = squares.clamp(min=0).flatten(1)  # (B, S * 7)
        u = self.square_scale(cells)
        w = self.square_shift(cells)
        gather = index.unsqueeze(-1).expand(-1, -1, u.shape[-1])
        u = torch.gather(u, 1, gather).unflatten(1, (s, RACK_SIZE))
        w = torch.gather(w, 1, gather).unflatten(1, (s, RACK_SIZE))
        on_board = u * self.glyph_scale(glyphs) + w + self.glyph_shift(glyphs)
        tiles = torch.where(placed.unsqueeze(-1), on_board, self.exchanged(glyphs))
        tiles = tiles * (glyphs > 0).unsqueeze(-1).to(tiles.dtype)
        leave = leave_counts(rack, glyphs)
        leave_features = torch.cat([leave / tile_counts, (leave == 0).to(leave.dtype)], dim=-1)
        return (
            tiles.sum(dim=2)
            + self.leave(leave_features)
            + self.move_scalars(scalars)
            + self.pooled(pooled).unsqueeze(1)
        )


class CrossLayer(nn.Module):
    """Pre-norm attention of the move tokens to the trunk's tokens, then a GELU
    MLP, each on its own residual."""

    def __init__(self, width: int, trunk_width: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.q_norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(trunk_width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, MLP_RATIO * width)
        self.down = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """x (B, S, D), tokens (B, T, C) -> (B, S, D)."""
        b, s, d = x.shape
        h = self.num_heads
        q = self.q(self.q_norm(x)).reshape(b, s, h, d // h).transpose(1, 2)
        k, v = (
            self.kv(tokens)
            .reshape(b, tokens.shape[1], 2, h, d // h)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        context = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, d)
        x = x + self.out(context)
        return x + self.down(F.gelu(self.up(self.mlp_norm(x))))


class ActionValueModel(nn.Module):
    def __init__(self, trunk: ValueNetShape, head: HeadShape):
        super().__init__()
        self.shape = trunk
        self.head_shape = head
        self.register_buffer(
            "tile_counts", torch.tensor(TILE_COUNTS, dtype=torch.float32), persistent=False
        )
        trunk_cls = TransformerTrunk if trunk.trunk == TRUNK_TRANSFORMER else ConvTrunk
        self.trunk = trunk_cls(trunk)
        self.move_tokens = MoveTokens(trunk.width, head.width)
        self.layers = nn.ModuleList(
            CrossLayer(head.width, trunk.width, head.heads) for _ in range(head.layers)
        )
        d = head.width
        self.value = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def load_value_trunk(self, value_net_weights: dict):
        """Take the trunk of a value network's state dict `value_net_weights`,
        which must have this model's trunk shape."""
        prefix = "trunk."
        trunk = {
            k.removeprefix(prefix): v for k, v in value_net_weights.items() if k.startswith(prefix)
        }
        self.trunk.load_state_dict(trunk)

    def trunk_features(
        self, input_spatial: torch.Tensor, input_scalar: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The squares' features (B, 225, C), the pooled vector (B, 3C), and
        the tokens the head's layers read (B, T, C)."""
        features = scalar_features(input_scalar, self.tile_counts)
        if self.shape.trunk != TRUNK_TRANSFORMER:
            x, pooled = self.trunk(input_spatial, features)
            cells = x.flatten(2).transpose(1, 2)
            return cells, pooled, cells
        tokens = self.trunk.tokens(input_spatial, features)
        cells = tokens[:, :BOARD_CELLS]
        pooled = torch.cat([cells.mean(dim=1), cells.max(dim=1).values, tokens[:, -1]], dim=1)
        return cells, pooled, tokens

    def forward(
        self, input_spatial: torch.Tensor, input_scalar: torch.Tensor, input_moves: torch.Tensor
    ) -> torch.Tensor:
        """(B, 83, 15, 15), (B, 126), (B, S, move floats) -> (B, S) value
        logits."""
        cells, pooled, tokens = self.trunk_features(input_spatial, input_scalar)
        rack = input_scalar[:, VALUE_LAYOUT["my_leave0"] : VALUE_LAYOUT["my_leave0"] + N_TILES]
        x = self.move_tokens(cells, pooled, rack, self.tile_counts, input_moves)
        for layer in self.layers:
            x = layer(x, tokens)
        return self.value(x).squeeze(-1)
