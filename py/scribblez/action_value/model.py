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
vector, and a term for the cross-checks the move changes
(docs/plans/deep_bot_action_values.md, "The cross-check gap"): each changed
square's trunk features and its masks before and after the move meet in a
narrow vector (`HeadShape.cross_width`) through a GELU, and the squares' sum
is projected to the head's width. `layers` attention layers then let each
move's token read the trunk's tokens (the token head): a transformer's every
token, a conv tower's squares. At 0 layers the move's value is a small
network of the sum alone (the factored head), which a move generator can
evaluate as it enumerates moves. The output is the value's logit; its
sigmoid is the value.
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
MASK_LETTERS = 26
# A cross-check slot's features: its masks before and after, and its axis.
CROSS_FEATURES = 2 * MASK_LETTERS + 1


@dataclass(frozen=True)
class HeadShape:
    width: int = 64
    layers: int = 1  # 0: the factored head
    heads: int = 2
    cross_width: int = 16  # a changed cross-check's vector, before the sum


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


def unpack_masks(chunks: torch.Tensor, bit_scales: torch.Tensor) -> torch.Tensor:
    """(..., mask chunks) -> (..., MASK_LETTERS) bits: bit i of a chunk is
    floor(x / 2^i) - 2 floor(x / 2^(i + 1)), with `bit_scales` the 2^-i. Exact
    in FP32 and FP16, whose integers reach past a chunk's (not in bfloat16's;
    autocast leaves these elementwise ops in FP32)."""
    top = float(2 ** LAYOUT["mask_chunk_bits"] - 1)
    x = chunks.clamp(0.0, top).unsqueeze(-1) * bit_scales
    bits = torch.floor(x) - 2.0 * torch.floor(x * 0.5)
    return bits.flatten(-2)[..., :MASK_LETTERS]


def cross_check_columns(
    moves: torch.Tensor, bit_scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, S, move floats) -> each slot's changed squares (B, S, K) long, -1
    where none, and their features (B, S, K, CROSS_FEATURES): the masks before
    and after as bits, then the axis."""
    cells = slot_column(moves, LAYOUT["slot_cell"]).long().clamp(-1, BOARD_CELLS - 1)
    masks = [
        unpack_masks(mask_chunks(moves, LAYOUT[at]), bit_scales)
        for at in ("slot_before0", "slot_after0")
    ]
    axis = slot_column(moves, LAYOUT["slot_axis"]).unsqueeze(-1)
    return cells, torch.cat([*masks, axis], dim=-1)


def mask_chunks(moves: torch.Tensor, offset: int) -> torch.Tensor:
    """(B, S, move floats) -> (B, S, K, mask chunks): the mask at `offset` of
    each cross-check slot."""
    chunks = range(LAYOUT["mask_chunks"])
    return torch.stack([slot_column(moves, offset + j) for j in chunks], dim=-1)


def slot_column(moves: torch.Tensor, offset: int) -> torch.Tensor:
    """(B, S, move floats) -> (B, S, K): the float at `offset` of each
    cross-check slot. A strided slice rather than a reshape, which an ONNX
    trace would fix at the traced move count."""
    first = LAYOUT["cross_check0"] + offset
    end = LAYOUT["cross_check0"] + LAYOUT["cross_check_slots"] * LAYOUT["cross_check_slot_floats"]
    return moves[..., first : end : LAYOUT["cross_check_slot_floats"]]


def gathered(features: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """features (B, 225, F) at cells (B, S, N), each clamped to a square ->
    (B, S, N, F)."""
    _, s, n = cells.shape
    index = cells.clamp(min=0).flatten(1).unsqueeze(-1).expand(-1, -1, features.shape[-1])
    return torch.gather(features, 1, index).unflatten(1, (s, n))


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

    def __init__(self, trunk_width: int, head_width: int, cross_width: int):
        super().__init__()
        c, d, r = trunk_width, head_width, cross_width
        self.square_scale = nn.Linear(c, d)  # u
        self.square_shift = nn.Linear(c, d)  # w
        self.glyph_scale = nn.Embedding(GLYPH_KINDS, d)  # a
        self.glyph_shift = nn.Embedding(GLYPH_KINDS, d)  # b
        self.exchanged = nn.Embedding(GLYPH_KINDS, d)  # x
        self.leave = nn.Linear(2 * N_TILES, d)
        self.move_scalars = nn.Linear(MOVE_SCALARS, d)
        self.pooled = nn.Linear(3 * c, d)
        self.cross_squares = nn.Linear(c, 2 * r)
        self.cross_masks = nn.Linear(CROSS_FEATURES, 2 * r)
        self.cross_out = nn.Linear(r, d)
        nn.init.normal_(self.glyph_scale.weight, mean=1.0, std=0.02)
        scales = 2.0 ** -torch.arange(LAYOUT["mask_chunk_bits"], dtype=torch.float32)
        self.register_buffer("bit_scales", scales, persistent=False)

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
        placed = squares >= 0
        u = gathered(self.square_scale(cells), squares)
        w = gathered(self.square_shift(cells), squares)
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
            + self.cross_checks(cells, moves)
        )

    def cross_checks(self, cells: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        """The changed cross-checks' term (B, S, D): per square, GELU(scale *
        mask_scale + shift + mask_shift), its trunk features giving scale and
        shift and its masks and axis mask_scale and mask_shift, summed over
        the move's squares and projected."""
        squares, features = cross_check_columns(moves, self.bit_scales)
        scale, shift = gathered(self.cross_squares(cells), squares).chunk(2, dim=-1)
        mask_scale, mask_shift = self.cross_masks(features).chunk(2, dim=-1)
        h = F.gelu(scale * mask_scale + shift + mask_shift)
        h = h * (squares >= 0).unsqueeze(-1).to(h.dtype)
        return self.cross_out(h.sum(dim=2))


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
        self.move_tokens = MoveTokens(trunk.width, head.width, head.cross_width)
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
