// The prefilter viewer's data, as py/scribblez/deep_bot/prefilter_viewer.py
// builds it from a deep_bot tag's prefilter misses;
// py/scripts/deep_bot/prefilter_viewer.py serves it at /api/prefilter.
import { BoardPosition } from '../components/ComparisonBoard';
import { PlacedTile } from '../types';

export interface PrefilterMove {
  move: string; // GCG notation
  display: string; // the same with played-through tiles spelled out: "A4 (mO)u(N)T"
  tiles: PlacedTile[];
  equity_rank: number; // 1-based, in static equity's order over every legal move
  score: number;
  equity: number;
  // The value network's win value, P(win) + ½P(draw); null where the blank rule
  // left the move unvalued.
  value: number | null;
  shortfall: number | null; // the turn's best value minus this one's
}

export interface PrefilterPosition extends BoardPosition {
  name: string; // "<.slog stem>-g<game>-turn<N>"
  release: number; // the release that played the game, and that values it here
  turn: number; // 1-based
  played: string; // the move played, GCG notation
  legal: number;
  valued: number; // the legal moves the blank rule kept
  exploring: boolean; // the turn was an exploratory move
  // The record's equity rank of the best value, and the rank found again here.
  record_best_rank: number;
  best_rank: number;
  // The record's shortfall at each of its cutoffs K: the best value minus the
  // best within static equity's top K.
  record_shortfall: Record<string, number>;
  // The value network's best moves outside the top K, best first.
  outside: PrefilterMove[];
  top: PrefilterMove[]; // static equity's top K, in its order
}

export interface PrefilterData {
  tag: string;
  keep_k: number; // K, the tag's prefilter_keep_k
  bonuses: (string | null)[][];
  tile_scores: Record<string, number>;
  positions: PrefilterPosition[]; // oldest first
}
