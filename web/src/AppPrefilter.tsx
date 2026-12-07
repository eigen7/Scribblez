import { useCallback, useEffect, useState } from 'react';
import {
  BoardColumn,
  SECTIONS,
  Section,
  UnseenPane,
  useArrowKeys,
} from './components/ComparisonBoard';
import { PrefilterData, PrefilterMove, PrefilterPosition } from './lib/prefilterTypes';

// The prefilter viewer (`?tool=prefilter`): step through a deep_bot tag's
// prefilter misses, the test turns whose value network's best move ranked
// outside static equity's top K. The value network's best moves outside the
// top K are listed above the top K itself; up to one move is selected in each
// list (click again to deselect), and the board shows the selected moves --
// together, or in turn, fading, when they share a square. ←/→ change position,
// ↑/↓ move the selection within the list last clicked.

type Selection = Record<Section, number | null>; // an index into the section's list

const sectionMoves = (p: PrefilterPosition, s: Section) => (s === 'outside' ? p.outside : p.top);

// Win values and their differences, in percentage points.
const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
const pts = (v: number) => (100 * v).toFixed(2);
const signed = (v: number) => `${v >= 0 ? '+' : ''}${v}`;

// --- navigation ----------------------------------------------------------------

type Order = 'time' | 'shortfall';

// The viewer's navigation, kept in the URL's hash so a refresh (or a copied
// link) reopens the same position under the same filters:
// "#pos=<name>&order=<time|shortfall>&min=<points>&explore=hide".
interface Nav {
  pos: string | null;
  order: Order;
  // The least shortfall at K shown, in percentage points of win value: a
  // decided game values every move near 0 or 1, and its "miss" is noise.
  min: number;
  hideExploring: boolean;
}

const DEFAULT_MIN = 0.1;

function parseNav(hash: string): Nav {
  const params = new URLSearchParams(hash.replace(/^#/, ''));
  const min = Number(params.get('min'));
  return {
    pos: params.get('pos'),
    order: params.get('order') === 'shortfall' ? 'shortfall' : 'time',
    min: params.has('min') && !Number.isNaN(min) ? min : DEFAULT_MIN,
    hideExploring: params.get('explore') === 'hide',
  };
}

function formatNav(nav: Nav): string {
  const params = new URLSearchParams();
  if (nav.pos !== null) params.set('pos', nav.pos);
  if (nav.order !== 'time') params.set('order', nav.order);
  if (nav.min !== DEFAULT_MIN) params.set('min', String(nav.min));
  if (nav.hideExploring) params.set('explore', 'hide');
  return `#${params.toString()}`;
}

// The navigation state, read from the URL's hash on load and written back to
// it (without a history entry) on every change.
function useNav(): [Nav, (update: (n: Nav) => Nav) => void] {
  const [nav, setNav] = useState<Nav>(() => parseNav(window.location.hash));
  useEffect(() => {
    window.history.replaceState(null, '', formatNav(nav));
  }, [nav]);
  return [nav, setNav];
}

const shortfallAtK = (data: PrefilterData, p: PrefilterPosition) =>
  p.record_shortfall[String(data.keep_k)] ?? 0;

// The positions the filters pass, as indices into data.positions, in the
// chosen order.
function shownPositions(data: PrefilterData, nav: Nav): number[] {
  const shown = data.positions.flatMap((p, i) =>
    100 * shortfallAtK(data, p) >= nav.min && !(nav.hideExploring && p.exploring) ? [i] : [],
  );
  if (nav.order === 'shortfall')
    shown.sort((a, b) => shortfallAtK(data, data.positions[b]) - shortfallAtK(data, data.positions[a]));
  return shown;
}

// --- the move lists ------------------------------------------------------------

const SECTION_TITLE = (keepK: number): Record<Section, string> => ({
  outside: `Value network's best outside the top ${keepK}`,
  hasty: `Static equity's top ${keepK}`,
});

// The best value within static equity's top K, the earliest on ties.
function bestInTop(p: PrefilterPosition): number | null {
  let best: number | null = null;
  p.top.forEach((m, i) => {
    if (m.value !== null && (best === null || m.value > p.top[best].value!)) best = i;
  });
  return best;
}

// A position opens on the value network's best beside the best of the top K.
const openingSelection = (p: PrefilterPosition): Selection => ({
  outside: p.outside.length ? 0 : null,
  hasty: bestInTop(p),
});

function MoveRow({
  move, selected, played, bestOfTop, onSelect,
}: {
  move: PrefilterMove;
  selected: boolean;
  played: boolean;
  bestOfTop: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      className={`survey-move prefilter-move${selected ? ' selected' : ''}`}
      aria-pressed={selected}
      onClick={onSelect}
    >
      <span className="survey-move-rank" title="rank in static equity">#{move.equity_rank}</span>
      <span className="survey-move-name">
        {move.display}
        {bestOfTop && <span className="prefilter-best-of-top" title="the best value in the top K"> ★</span>}
        {played && <span className="survey-move-played" title="the move the game played"> ●</span>}
      </span>
      <span className="survey-move-score" title="points the move scores">{move.score}</span>
      <span className="survey-move-score" title="static equity">{move.equity.toFixed(1)}</span>
      <span className="survey-move-win" title="the value network's win value">
        {move.value === null ? '—' : pct(move.value)}
      </span>
      <span className="survey-move-sigma" title="below the turn's best value, in points of win%">
        {move.shortfall === null ? 'blank rule' : move.shortfall === 0 ? 'best' : `−${pts(move.shortfall)}`}
      </span>
    </button>
  );
}

function MoveSection({
  section, keepK, position, selection, onToggle,
}: {
  section: Section;
  keepK: number;
  position: PrefilterPosition;
  selection: Selection;
  onToggle: (section: Section, index: number) => void;
}) {
  const best = section === 'hasty' ? bestInTop(position) : null;
  return (
    <div className={`survey-move-section survey-tint-${section}`}>
      <div className="survey-moves-title">{SECTION_TITLE(keepK)[section]}</div>
      <div className="prefilter-move-list">
        {sectionMoves(position, section).map((m, i) => (
          <MoveRow
            key={m.move}
            move={m}
            selected={selection[section] === i}
            played={m.move === position.played}
            bestOfTop={i === best}
            onSelect={() => onToggle(section, i)}
          />
        ))}
      </div>
    </div>
  );
}

// --- the header ----------------------------------------------------------------

function PositionSummary({ data, position }: { data: PrefilterData; position: PrefilterPosition }) {
  const [mine, theirs] = [position.scores[position.mover], position.scores[1 - position.mover]];
  const again =
    position.best_rank !== position.record_best_rank ? ` (valued again: #${position.best_rank})` : '';
  return (
    <>
      release {position.release} · turn {position.turn} · to move {mine}–{theirs} (
      {signed(mine - theirs)}) · bag {position.bag_size} · {position.legal} legal, {position.valued}{' '}
      valued · best at equity #{position.record_best_rank}
      {again} · top {data.keep_k} short by {pts(shortfallAtK(data, position))} pts
      {position.exploring && ' · exploratory move'}
    </>
  );
}

function Filters({ nav, setNav }: { nav: Nav; setNav: (update: (n: Nav) => Nav) => void }) {
  return (
    <span className="prefilter-filters">
      <label>
        order{' '}
        <select
          value={nav.order}
          onChange={(e) => setNav((n) => ({ ...n, order: e.target.value as Order }))}
        >
          <option value="time">oldest first</option>
          <option value="shortfall">largest shortfall first</option>
        </select>
      </label>
      <label title="hide misses whose top K falls short by less, in points of win%: decided games">
        shortfall ≥{' '}
        <input
          type="number"
          min={0}
          step={0.1}
          value={nav.min}
          onChange={(e) => setNav((n) => ({ ...n, min: e.target.value === '' ? 0 : Number(e.target.value) }))}
        />{' '}
        pts
      </label>
      <label>
        <input
          type="checkbox"
          checked={nav.hideExploring}
          onChange={(e) => setNav((n) => ({ ...n, hideExploring: e.target.checked }))}
        />{' '}
        hide exploratory moves
      </label>
    </span>
  );
}

function PositionHeader({
  data, position, index, total, nav, setNav, onStep,
}: {
  data: PrefilterData;
  position: PrefilterPosition | null;
  index: number;
  total: number;
  nav: Nav;
  setNav: (update: (n: Nav) => Nav) => void;
  onStep: (d: number) => void;
}) {
  const all = data.positions.length;
  return (
    <div className="survey-header">
      <button type="button" onClick={() => onStep(-1)} disabled={index <= 0} aria-label="previous position">
        ←
      </button>
      <div className="survey-header-text">
        <div className="survey-header-title">
          {data.tag} · {position ? `${index + 1} / ${total}` : '0 / 0'}
          {total < all && ` (of ${all})`}
          {position && ` · ${position.name}`}
        </div>
        <div className="survey-header-sub">
          {position ? <PositionSummary data={data} position={position} /> : 'no miss passes the filters'}
        </div>
        <div className="survey-header-sub">
          <Filters nav={nav} setNav={setNav} />
        </div>
      </div>
      <button type="button" onClick={() => onStep(1)} disabled={index >= total - 1} aria-label="next position">
        →
      </button>
    </div>
  );
}

// --- one position ----------------------------------------------------------------

function MoveFacts({ move, section }: { move: PrefilterMove; section: Section }) {
  const rows: [string, string][] = [
    ['equity rank', `#${move.equity_rank}`],
    ['score / equity', `${move.score} / ${move.equity.toFixed(1)}`],
    ['win value', move.value === null ? 'not valued (blank rule)' : pct(move.value)],
    ['below the best', move.shortfall === null ? '—' : `${pts(move.shortfall)} pts`],
  ];
  return (
    <div className={`survey-stats prefilter-facts survey-tint-${section}`}>
      <div className="survey-stats-move">{move.display}</div>
      {rows.map(([label, value]) => (
        <div className="survey-stat-row" key={label}>
          <span className="survey-stat-label">{label}</span>
          <span className="survey-stat-value">{value}</span>
        </div>
      ))}
    </div>
  );
}

// One position's view. Mounted afresh per position (keyed by the caller), so the
// selection always opens on that position's own comparison.
function PositionView({ data, position }: { data: PrefilterData; position: PrefilterPosition }) {
  const [selection, setSelection] = useState<Selection>(() => openingSelection(position));
  const [active, setActive] = useState<Section>('outside');

  const toggle = useCallback((section: Section, i: number) => {
    setActive(section);
    setSelection((s) => ({ ...s, [section]: s[section] === i ? null : i }));
  }, []);
  const nudge = useCallback(
    (d: number) => {
      const n = sectionMoves(position, active).length;
      if (!n) return;
      setSelection((s) => {
        const at = s[active];
        return { ...s, [active]: at === null ? 0 : Math.min(Math.max(at + d, 0), n - 1) };
      });
    },
    [position, active],
  );
  useArrowKeys('vertical', nudge);

  const selected = (s: Section) => (selection[s] === null ? null : sectionMoves(position, s)[selection[s]!]);
  const previews = { outside: selected('outside'), hasty: selected('hasty') };
  return (
    <div className="survey-body">
      <div className="survey-left prefilter-left">
        {SECTIONS.map((s) => (
          <MoveSection
            key={s}
            section={s}
            keepK={data.keep_k}
            position={position}
            selection={selection}
            onToggle={toggle}
          />
        ))}
      </div>
      <BoardColumn style={data} position={position} previews={previews} />
      <div className="survey-right">
        <div className="survey-stats-columns">
          {SECTIONS.map((s) => {
            const m = previews[s];
            return m && <MoveFacts key={s} move={m} section={s} />;
          })}
        </div>
        <UnseenPane style={data} position={position} />
      </div>
    </div>
  );
}

export default function AppPrefilter() {
  const [data, setData] = useState<PrefilterData | null>(null);
  const [error, setError] = useState('');
  const [nav, setNav] = useNav();

  useEffect(() => {
    fetch('/api/prefilter')
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);

  // The current position is the named one, or the first the filters pass.
  const shown = data ? shownPositions(data, nav) : [];
  const at = Math.max(0, shown.findIndex((i) => data!.positions[i].name === nav.pos));
  const step = useCallback(
    (d: number) => {
      if (!shown.length) return;
      const next = shown[Math.min(Math.max(at + d, 0), shown.length - 1)];
      setNav((n) => ({ ...n, pos: data!.positions[next].name }));
    },
    [shown, at, data, setNav],
  );
  useArrowKeys('horizontal', step);

  if (error) return <div className="survey-message">Could not load the misses: {error}</div>;
  if (!data) return <div className="survey-message">Loading…</div>;

  const position = shown.length ? data.positions[shown[at]] : null;
  return (
    <div className="survey-root">
      <PositionHeader
        data={data}
        position={position}
        index={at}
        total={shown.length}
        nav={nav}
        setNav={setNav}
        onStep={step}
      />
      {position && <PositionView key={position.name} data={data} position={position} />}
    </div>
  );
}
