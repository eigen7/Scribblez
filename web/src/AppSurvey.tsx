import { useCallback, useEffect, useState } from 'react';
import {
  BoardColumn,
  Previews,
  SECTIONS,
  Section,
  UnseenPane,
  useArrowKeys,
} from './components/ComparisonBoard';
import { BagFilter, NavState, formatNav, parseNav, passesBag } from './lib/surveyNav';
import {
  SurveyData,
  SurveyMove,
  SurveyMoveStats,
  SurveyPosition,
  isOutsidePlay,
} from './lib/surveyTypes';

// At most one move is selected in each section of the list.
type Selection = Record<Section, number | null>; // an index into position.moves

const SECTION_TITLE: Record<Section, string> = {
  outside: 'Best-simming plays outside the top',
  hasty: 'Hasty top moves',
};

const sectionOf = (m: SurveyMove): Section => (isOutsidePlay(m) ? 'outside' : 'hasty');
const signed = (v: number, digits = 1) => `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;
// A pass outside the static-equity ranking has rank 0: "unranked" in a stats
// panel, a dash in the narrow list column.
const rankLabel = (rank: number) => (rank > 0 ? `#${rank}` : 'unranked');
const rankCell = (rank: number) => (rank > 0 ? `#${rank}` : '—');

// A position opens on its best outside play beside HastyBot's own first choice.
function openingSelection(position: SurveyPosition): Selection {
  const outside = position.moves.findIndex(isOutsidePlay);
  const top = position.moves.findIndex((m) => !isOutsidePlay(m) && m.hasty_rank === 1);
  return { outside: outside >= 0 ? outside : null, hasty: top >= 0 ? top : null };
}

// What each bin of the tool's histograms covers (sim/rollout_report.h).
const scoreBinLabel = (bin: number, bins: number) =>
  bin === bins - 1 ? 'scored 100 or more' : `scored ${10 * bin}–${10 * bin + 9}`;
const marginBinLabel = (bin: number, bins: number) => {
  if (bin === 0) return 'final margin below −200';
  if (bin === bins - 1) return 'final margin +200 or more';
  const lo = -200 + 25 * (bin - 1);
  return `final margin ${signed(lo, 0)} to ${signed(lo + 24, 0)}`;
};

// A histogram drawn sideways: one thin row per bin, low values at the top, the
// bar's length its share of the rollouts. Both stats columns scale to the same
// `peakShare`, so with the columns side by side a bin sits at the same height in
// each and the two distributions compare by eye. Each row's tooltip says what it
// covers and how many rollouts landed there; `zeroBin` is marked so the eye
// finds the sign.
function Histogram({
  bins, zeroBin, binLabel, peakShare,
}: {
  bins: number[];
  zeroBin?: number;
  binLabel: (bin: number, bins: number) => string;
  peakShare: number;
}) {
  const total = Math.max(1, bins.reduce((a, b) => a + b, 0));
  return (
    <div className="survey-hist">
      {bins.map((n, i) => (
        <div
          className={`survey-hist-slot${i === zeroBin ? ' zero' : ''}`}
          key={i}
          title={`${binLabel(i, bins.length)}: ${n} rollouts (${((100 * n) / total).toFixed(1)}%)`}
        >
          <div
            className="survey-hist-bar"
            style={{ width: `${(100 * n) / total / Math.max(peakShare, 1e-9)}%` }}
          />
        </div>
      ))}
    </div>
  );
}

// The largest single-bin share of each histogram across the shown moves: the
// common scale their bars are drawn to.
interface HistPeaks {
  margin: number;
  oppReply: number;
  selfNext: number;
}

function peakShare(bins: number[]): number {
  return Math.max(...bins) / Math.max(1, bins.reduce((a, b) => a + b, 0));
}

function histPeaks(moves: SurveyMove[]): HistPeaks {
  const all = moves.flatMap((m) => (m.stats ? [m.stats] : []));
  const over = (pick: (s: SurveyMoveStats) => number[]) =>
    Math.max(0, ...all.map((s) => peakShare(pick(s))));
  return {
    margin: over((s) => s.delta_hist),
    oppReply: over((s) => s.opp_reply.score_hist),
    selfNext: over((s) => s.self_next.score_hist),
  };
}

function StatRow({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="survey-stat-row" title={hint}>
      <span className="survey-stat-label">{label}</span>
      <span className="survey-stat-value">{value}</span>
    </div>
  );
}

function NextMovePanel({
  title, stats, peak,
}: { title: string; stats: SurveyMoveStats['opp_reply']; peak: number }) {
  return (
    <div className="survey-stat-group">
      <div className="survey-stat-title">{title}</div>
      <StatRow label="mean score" value={stats.score.toFixed(1)} />
      <StatRow label="bingo" value={`${stats.bingo_pct.toFixed(1)}%`} />
      {stats.bingo_spot ? (
        <StatRow
          label={`bingo@${stats.bingo_spot.at}`}
          value={`${stats.bingo_spot.pct.toFixed(1)}%`}
          hint="the commonest spot the bingos went down at (first tile placed; row first = across), as a share of all rollouts"
        />
      ) : (
        <StatRow label={'\u00a0'} value="" />
      )}
      <StatRow
        label="beside this move"
        value={`${stats.adjacent_pct.toFixed(1)}%`}
        hint="plays that laid a tile next to one this move placed"
      />
      <Histogram bins={stats.score_hist} binLabel={scoreBinLabel} peakShare={peak} />
    </div>
  );
}

// The comparison row: an outside move's win% over the best top move. Kept,
// blank, on a top move, so two panels line up row for row.
function VersusRow({ move }: { move: SurveyMove }) {
  if (move.gain_pct === undefined) return <StatRow label={'\u00a0'} value="" />;
  const sigmas = move.sigmas !== undefined ? `, ${signed(move.sigmas)}σ` : '';
  return (
    <StatRow
      label={`vs ${move.versus}`}
      value={`${signed(move.gain_pct)} pts${sigmas}`}
      hint="win% against the best of the hasty top moves, over the same rollouts"
    />
  );
}

function MoveFacts({ move }: { move: SurveyMove }) {
  return (
    <div className="survey-stat-group">
      <StatRow label="hasty rank" value={rankLabel(move.hasty_rank)} />
      <StatRow label="score / equity" value={`${move.score} / ${move.equity.toFixed(1)}`} />
      <StatRow label="leave" value={move.leave || '—'} />
    </div>
  );
}

// Every panel has the same rows in the same order -- a row that does not apply
// to a move is kept, blank -- so two panels side by side line up row for row.
function StatsPanel({
  move, section, peaks,
}: { move: SurveyMove; section: Section; peaks: HistPeaks }) {
  const s = move.stats;
  return (
    <div className={`survey-stats survey-tint-${section}`}>
      <div className="survey-stats-move">{move.display}</div>
      <MoveFacts move={move} />
      <div className="survey-stat-group">
        <div className="survey-stat-title">Confirming sim ({s.rollouts})</div>
        <StatRow label="win" value={`${s.win_pct.toFixed(1)}%`} />
        <StatRow label="spread" value={`${signed(s.spread)} ± ${s.spread_sd.toFixed(0)} sd`} />
        <VersusRow move={move} />
        {/* bin 9 of the tool's 18 holds margins in [0, 25) */}
        <Histogram
          bins={s.delta_hist}
          zeroBin={9}
          binLabel={marginBinLabel}
          peakShare={peaks.margin}
        />
      </div>
      <NextMovePanel title="Opponent's reply" stats={s.opp_reply} peak={peaks.oppReply} />
      <NextMovePanel title="Our next move" stats={s.self_next} peak={peaks.selfNext} />
      <div className="survey-stat-group">
        <div className="survey-stat-title">Game end</div>
        <StatRow label="we play out" value={`${s.self_went_out_pct.toFixed(1)}%`} />
        <StatRow label="they play out" value={`${s.opp_went_out_pct.toFixed(1)}%`} />
        <StatRow label="we pass" value={`${s.self_passed_pct.toFixed(1)}%`} hint="rollouts in which we passed at least once" />
        <StatRow label="they pass" value={`${s.opp_passed_pct.toFixed(1)}%`} hint="rollouts in which they passed at least once" />
        <StatRow label="stuck on their rack" value={s.opp_stranded.toFixed(1)} hint="mean tile value" />
        <StatRow label="stuck on ours" value={s.self_stranded.toFixed(1)} hint="mean tile value" />
        <StatRow label="settlement swing" value={signed(s.end_swing)} />
      </div>
    </div>
  );
}

function MoveRow({
  move, selected, played, onSelect,
}: { move: SurveyMove; selected: boolean; played: boolean; onSelect: () => void }) {
  const classes = ['survey-move', selected && 'selected', move.beats_cut && 'winner']
    .filter(Boolean)
    .join(' ');
  return (
    <button type="button" className={classes} aria-pressed={selected} onClick={onSelect}>
      <span className="survey-move-rank">{rankCell(move.hasty_rank)}</span>
      <span className="survey-move-name">
        {move.display}
        {played && <span className="survey-move-played" title="the move the game played"> ●</span>}
      </span>
      <span className="survey-move-score" title="points the move scores">{move.score}</span>
      <span className="survey-move-win" title="confirming-sim win%">
        {move.win_pct.toFixed(1)}%
      </span>
      <span className="survey-move-sigma">
        {move.sigmas !== undefined ? `${signed(move.sigmas)}σ` : ''}
      </span>
    </button>
  );
}

function MoveSection({
  section, position, selection, onToggle,
}: {
  section: Section;
  position: SurveyPosition;
  selection: Selection;
  onToggle: (section: Section, index: number) => void;
}) {
  return (
    <div className={`survey-move-section survey-tint-${section}`}>
      <div className="survey-moves-title">{SECTION_TITLE[section]}</div>
      {position.moves.map((m, i) =>
        sectionOf(m) !== section ? null : (
          <MoveRow
            key={m.move}
            move={m}
            selected={selection[section] === i}
            played={m.move === position.played}
            onSelect={() => onToggle(section, i)}
          />
        ),
      )}
    </div>
  );
}

function BagInput({
  label, value, onChange,
}: { label: string; value: number | null; onChange: (v: number | null) => void }) {
  return (
    <input
      type="number"
      min={0}
      max={100}
      aria-label={label}
      placeholder={label === 'minimum bag' ? 'min' : 'max'}
      value={value ?? ''}
      onChange={(e) => onChange(e.target.value === '' ? null : Number(e.target.value))}
    />
  );
}

// The bag filter: positions with a bag size in [min, max], either bound open.
function BagFilterControl({ bag, onChange }: { bag: BagFilter; onChange: (b: BagFilter) => void }) {
  return (
    <span className="survey-bag-filter">
      bag <BagInput label="minimum bag" value={bag.min} onChange={(min) => onChange({ ...bag, min })} />
      –<BagInput label="maximum bag" value={bag.max} onChange={(max) => onChange({ ...bag, max })} />
    </span>
  );
}

function PositionSummary({ position }: { position: SurveyPosition }) {
  const [mine, theirs] = [position.scores[position.mover], position.scores[1 - position.mover]];
  return (
    <>
      turn {position.turn} · to move {mine}–{theirs} ({signed(mine - theirs, 0)}) · bag{' '}
      {position.bag_size} ·{' '}
      {`${position.num_legal_moves} legal moves · `}
      {position.solved_endgames ? 'endgames solved' : 'greedy endgames'}
    </>
  );
}

// `position` is null when the bag filter passes none of the `all` positions.
function PositionHeader({
  position, index, total, all, bag, onBag, onStep,
}: {
  position: SurveyPosition | null;
  index: number;
  total: number;
  all: number;
  bag: BagFilter;
  onBag: (b: BagFilter) => void;
  onStep: (d: number) => void;
}) {
  return (
    <div className="survey-header">
      <button type="button" onClick={() => onStep(-1)} disabled={index <= 0} aria-label="previous position">
        ←
      </button>
      <div className="survey-header-text">
        <div className="survey-header-title">
          {position ? `${index + 1} / ${total}` : `0 / 0`}
          {total < all && ` (of ${all})`}
          {position && ` · ${position.name}`}
        </div>
        <div className="survey-header-sub">
          {position ? <PositionSummary position={position} /> : 'no position passes the bag filter'}
          {' · '}
          <BagFilterControl bag={bag} onChange={onBag} />
        </div>
      </div>
      <button
        type="button"
        onClick={() => onStep(1)}
        disabled={index >= total - 1}
        aria-label="next position"
      >
        →
      </button>
    </div>
  );
}

// The selected moves, as the board previews them.
const previewsOf = (position: SurveyPosition, selection: Selection): Previews => ({
  outside: selection.outside === null ? null : position.moves[selection.outside],
  hasty: selection.hasty === null ? null : position.moves[selection.hasty],
});

// One position's view. Mounted afresh per position (keyed by the caller), so the
// selection always opens on that position's own comparison. ↑/↓ move the
// selection within the section last clicked.
function PositionView({ data, position }: { data: SurveyData; position: SurveyPosition }) {
  const [selection, setSelection] = useState<Selection>(() => openingSelection(position));
  const [active, setActive] = useState<Section>('outside');

  const toggle = useCallback((section: Section, i: number) => {
    setActive(section);
    setSelection((s) => ({ ...s, [section]: s[section] === i ? null : i }));
  }, []);
  // Move the active section's selection to its neighbouring row.
  const nudge = useCallback(
    (d: number) => {
      const rows = position.moves.flatMap((m, i) => (sectionOf(m) === active ? [i] : []));
      if (!rows.length) return;
      setSelection((s) => {
        const at = rows.indexOf(s[active] ?? -1);
        const next = at < 0 ? 0 : Math.min(Math.max(at + d, 0), rows.length - 1);
        return { ...s, [active]: rows[next] };
      });
    },
    [position, active],
  );
  useArrowKeys('vertical', nudge);

  const selectedSections = SECTIONS.filter((s) => selection[s] !== null);
  const peaks = histPeaks(selectedSections.map((s) => position.moves[selection[s]!]));
  return (
    <div className="survey-body">
      <div className="survey-left">
        <MoveSection section="outside" position={position} selection={selection} onToggle={toggle} />
        <MoveSection section="hasty" position={position} selection={selection} onToggle={toggle} />
        <UnseenPane style={data} position={position} />
      </div>
      <BoardColumn style={data} position={position} previews={previewsOf(position, selection)} />
      <div className="survey-right">
        <div className="survey-stats-columns">
          {selectedSections.map((section) => (
            <StatsPanel
              key={section}
              section={section}
              move={position.moves[selection[section]!]}
              peaks={peaks}
            />
          ))}
        </div>
      </div>
    </div>
  );
}

// The sim-survey viewer (`?tool=survey`): step through the positions where a
// play from outside the HastyBot top moves out-simmed them. Up to one move is
// selected in each section of the list (click again to deselect); their
// confirming-sim statistics sit side by side, row for row, and the board shows
// the selected moves -- together, or in turn, fading, when they share a square.
// ←/→ change position.
// The navigation state, read from the URL's hash on load and written back to
// it (without a history entry) on every change, so a refresh keeps both.
function useNav(): [NavState, (update: (n: NavState) => NavState) => void] {
  const [nav, setNav] = useState<NavState>(() => parseNav(window.location.hash));
  useEffect(() => {
    window.history.replaceState(null, '', formatNav(nav));
  }, [nav]);
  return [nav, setNav];
}

export default function AppSurvey() {
  const [data, setData] = useState<SurveyData | null>(null);
  const [error, setError] = useState('');
  const [nav, setNav] = useNav();

  useEffect(() => {
    fetch('/api/survey')
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);

  // The positions the filter passes, as indices into data.positions; the
  // current one is the named position, or the first that passes.
  const shown = (data?.positions ?? []).flatMap((p, i) => (passesBag(p, nav.bag) ? [i] : []));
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

  if (error) return <div className="survey-message">Could not load the survey: {error}</div>;
  if (!data) return <div className="survey-message">Loading…</div>;

  const index = shown.length ? shown[at] : -1;
  const position = index >= 0 ? data.positions[index] : null;
  return (
    <div className="survey-root">
      <PositionHeader
        position={position}
        index={at}
        total={shown.length}
        all={data.positions.length}
        bag={nav.bag}
        onBag={(bag) => setNav((n) => ({ ...n, bag }))}
        onStep={step}
      />
      {position && <PositionView key={position.name} data={data} position={position} />}
    </div>
  );
}
