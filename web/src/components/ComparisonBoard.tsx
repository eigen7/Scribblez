// The board half of the viewers that compare two lists of moves at a position
// (the sim-survey viewer, AppSurvey.tsx; the prefilter viewer,
// AppPrefilter.tsx): the position's board, racks and unseen tiles, with up to
// one selected move from each list previewed on the board in its list's tint.
import { useEffect, useState } from 'react';
import Board from './Board';
import Rack from './Rack';
import UnseenTiles from './UnseenTiles';
import { oppRackTiles } from '../lib/oppRack';
import { PlacedTile, TileInfo } from '../types';

const NOOP = () => {};
const DIM = 15;
// How long each of two selected moves holds the board before the other fades in.
const SHOW_MS = 3000;

// The two lists; at most one move is selected in each. The names are the
// sim-survey viewer's: 'outside' the moves from outside a cut, 'hasty' those
// inside it.
export type Section = 'outside' | 'hasty';
export const SECTIONS: readonly Section[] = ['outside', 'hasty'];

// Board tints of the two lists' previewed moves (index.css carries the same
// two colors as --survey-outside / --survey-hasty).
const SECTION_TINT: Record<Section, string> = {
  outside: 'rgba(230, 126, 34, 0.55)',
  hasty: 'rgba(142, 110, 220, 0.6)',
};

// A move as the board previews it.
export interface PreviewMove {
  move: string; // GCG notation
  tiles: PlacedTile[];
}

// The selected move of each list, null where none is.
export type Previews = Record<Section, PreviewMove | null>;

// What the board half shows of a position.
export interface BoardPosition {
  mover: number;
  rack: string;
  // The opponent's kept tiles where they are face up; '' under hidden leaves.
  opp_known_leave?: string;
  opp_rack_count: number;
  scores: [number, number];
  bag_size: number;
  board: (string | null)[][];
  // The opponent's move before this one ("O7 FLUNG +34", "exch 3", "pass") and
  // the squares it placed tiles on; null at the game's first turn.
  last_move: { text: string; squares: [number, number][] } | null;
}

// The tile art and premium squares the board draws with.
export interface BoardStyle {
  bonuses: (string | null)[][];
  tile_scores: Record<string, number>;
}

export function rackTiles(rack: string, tileScores: Record<string, number>): TileInfo[] {
  return [...rack].map((ch) =>
    ch === '?' ? { letter: '', score: 0, isBlank: true } : { letter: ch, score: tileScores[ch] ?? 0 },
  );
}

// The rack slots a move's tiles come from (a blank's slot is '?'), so the rack
// under the board shows the leave.
function usedRackIndices(rack: string, move: PreviewMove | null): Set<number> {
  const used = new Set<number>();
  for (const t of move?.tiles ?? []) {
    const want = t.isBlank ? '?' : t.letter;
    const slot = [...rack].findIndex((ch, i) => ch === want && !used.has(i));
    if (slot >= 0) used.add(slot);
  }
  return used;
}

const squaresOf = (m: PreviewMove) => new Set(m.tiles.map((t) => `${t.row},${t.col}`));

function overlap(a: PreviewMove, b: PreviewMove): boolean {
  const mine = squaresOf(a);
  return b.tiles.some((t) => mine.has(`${t.row},${t.col}`));
}

// The lists whose selected moves the board shows right now. Two moves that
// share no square are simply shown together; two that collide cannot be, so
// they take the board in turn, SHOW_MS apiece.
function useShownSections(previews: Previews): Section[] {
  const selected = SECTIONS.filter((s) => previews[s] !== null);
  const colliding = selected.length === 2 && overlap(previews.outside!, previews.hasty!);
  const [turn, setTurn] = useState<Section>('outside');
  useEffect(() => {
    if (!colliding) return undefined;
    setTurn('outside');
    const id = setInterval(() => setTurn((t) => (t === 'outside' ? 'hasty' : 'outside')), SHOW_MS);
    return () => clearInterval(id);
  }, [colliding, previews.outside, previews.hasty]);
  return colliding ? [turn] : selected;
}

// The per-cell tint grid <Board> draws: each shown move's squares in its
// list's color.
function moveTints(previews: Previews, shown: Section[]) {
  const grid: ({ color: string } | null)[][] = Array.from({ length: DIM }, () =>
    Array.from({ length: DIM }, () => null),
  );
  for (const section of shown)
    for (const t of previews[section]!.tiles) grid[t.row][t.col] = { color: SECTION_TINT[section] };
  return grid;
}

// The opponent's rack: under face-up leaves their kept tiles, then the tiles
// drawn since, shaded apart; under hidden leaves, unknown tiles alone.
function OppRack({ style, position }: { style: BoardStyle; position: BoardPosition }) {
  const known = position.opp_known_leave;
  const theirs = position.scores[1 - position.mover];
  const tiles = known
    ? oppRackTiles(known, known.length, position.opp_rack_count, style.tile_scores)
    : Array.from({ length: position.opp_rack_count }, () => ({ letter: '?', score: 0, isUnknown: true }));
  const note = known ? ' (green: drawn since their last move)' : '';
  return (
    <Rack
      tiles={tiles}
      usedIndices={new Set()}
      label={`Opponent · ${theirs} points${note}`}
      interactive={false}
      hideScoreForQuestion
    />
  );
}

export function BoardColumn({
  style, position, previews,
}: { style: BoardStyle; position: BoardPosition; previews: Previews }) {
  const shown = useShownSections(previews);
  const moves = shown.map((section) => previews[section]!);
  const alternating = shown.length === 1 && previews.outside !== null && previews.hasty !== null;
  const mine = position.scores[position.mover];
  const lastMove = position.last_move;
  return (
    <div className={`survey-board${alternating ? ' alternating' : ''}`}>
      <OppRack style={style} position={position} />
      {/* Keyed by what is shown, so an alternating move's tiles mount afresh and
          the fade-in restarts even on the squares both moves use. */}
      <div key={moves.map((m) => m.move).join('|')}>
        <Board
          board={position.board}
          bonuses={style.bonuses}
          candidateTiles={moves.flatMap((m) => m.tiles)}
          tileScores={style.tile_scores}
          cursorRow={null}
          cursorCol={null}
          cursorDir={null}
          interactive={false}
          onCellClick={NOOP}
          onCellDrop={NOOP}
          cellHighlights={moveTints(previews, shown)}
          lastMoveCells={new Set(lastMove?.squares.map(([r, c]) => `${r},${c}`))}
        />
      </div>
      {lastMove && <div className="survey-last-move">Last move: {lastMove.text}</div>}
      {/* With one move on the board the rack shows its leave; with two, whole. */}
      <Rack
        tiles={rackTiles(position.rack, style.tile_scores)}
        usedIndices={usedRackIndices(position.rack, moves.length === 1 ? moves[0] : null)}
        label={`To move · ${mine} points`}
        interactive={false}
        onTileClick={NOOP}
      />
    </div>
  );
}

export function UnseenPane({ style, position }: { style: BoardStyle; position: BoardPosition }) {
  return (
    <UnseenTiles
      alsoSeen={position.opp_known_leave}
      state={{
        type: 'state',
        board: position.board,
        bonuses: style.bonuses,
        rack: rackTiles(position.rack, style.tile_scores).map((t) => ({
          ...t,
          letter: t.isBlank ? '?' : t.letter,
        })),
        scores: position.scores,
        player_names: ['Player 1', 'Player 2'],
        bag_count: position.bag_size,
        opponent_rack_count: position.opp_rack_count,
        your_turn: false,
        game_over: false,
      }}
    />
  );
}

// `onKey` called with -1 / +1 for the two arrow keys `keys` names (←/→ or
// ↑/↓), except while typing in a field.
export function useArrowKeys(keys: 'horizontal' | 'vertical', onKey: (d: number) => void) {
  useEffect(() => {
    const [back, forward] = keys === 'horizontal' ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'];
    const handler = (e: KeyboardEvent) => {
      if (e.key !== back && e.key !== forward) return;
      if (e.target instanceof HTMLInputElement) return;
      onKey(e.key === back ? -1 : 1);
      e.preventDefault();
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [keys, onKey]);
}
