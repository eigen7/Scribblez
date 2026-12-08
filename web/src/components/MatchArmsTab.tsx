import { useCallback, useContext, useEffect, useState } from 'react';
import { getJSON } from '../lib/api';
import { TabActiveContext } from './TabActiveContext';
import { FigureTab } from './TrainingTabs';

// match_arms' Arms tab: a table of every declared arm -- its W/D/L and pair
// score once played, its running tally while it plays, or pending -- above a
// chart of the arms' pair scores (plots.match_arms_grid). The table polls
// /api/match_arms/arms (dashboard/match_arms_api.py) while the tab is shown;
// the dashboard updates an arm's tally as each of its rounds arrives, which
// the chart follows through the version token's match_arm_pairs_in_play.

type ArmRow = {
  name: string;
  player_spec: string;
  status: 'done' | 'partial' | 'pending';
  games?: number;
  wins?: number;
  draws?: number;
  losses?: number;
  score?: number;
  ci_half_width?: number;
  elapsed_s?: number;
  pairs_done?: number;
  pairs_total?: number;
};

type ArmsTable = { opponent: string; pairs_per_arm: number; arms: ArmRow[] };

const POLL_MS = 3000;
// The version-token entries whose change means the chart's data advanced.
const VERSION_KEYS = ['match_arm', 'match_arm_pairs_in_play'];
const EMPTY: React.CSSProperties = { color: '#556070', fontStyle: 'italic', padding: 20 };
const CELL: React.CSSProperties = { padding: '4px 14px 4px 0', whiteSpace: 'nowrap' };
const MONO: React.CSSProperties = { ...CELL, fontFamily: 'monospace', whiteSpace: 'normal' };
const NUM: React.CSSProperties = { ...CELL, textAlign: 'right', fontVariantNumeric: 'tabular-nums' };

// A match's wall time: 54 s, 12 m, 3 h 05 m.
function fmtDuration(s: number): string {
  if (s < 60) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.round(s / 60)} m`;
  return `${Math.floor(s / 3600)} h ${String(Math.round((s % 3600) / 60)).padStart(2, '0')} m`;
}

// Games per minute of match wall time; blank before any time is recorded.
function fmtRate(games: number, elapsedS: number): string {
  return elapsedS > 0 ? (60 * games / elapsedS).toFixed(1) : '';
}

function statusText(a: ArmRow): string {
  if (a.status === 'partial') return `${a.pairs_done}/${a.pairs_total} pairs`;
  return a.status;
}

function ArmTableRow({ arm }: { arm: ArmRow }) {
  const played = arm.status !== 'pending';
  const color = arm.status === 'done' ? '#1a1f28' : '#6b7785';
  return (
    <tr style={{ borderTop: '1px solid #e2e8f0', color }}>
      <td style={{ ...CELL, fontWeight: 600 }}>{arm.name}</td>
      <td style={CELL}>{statusText(arm)}</td>
      <td style={NUM}>{played ? `${arm.wins} / ${arm.draws} / ${arm.losses}` : ''}</td>
      <td style={NUM}>
        {played ? `${arm.score!.toFixed(3)} ± ${arm.ci_half_width!.toFixed(3)}` : ''}
      </td>
      <td style={NUM}>{played ? arm.games : ''}</td>
      <td style={NUM}>{played ? fmtDuration(arm.elapsed_s!) : ''}</td>
      <td style={NUM}>{played ? fmtRate(arm.games!, arm.elapsed_s!) : ''}</td>
      <td style={MONO}>{arm.player_spec}</td>
    </tr>
  );
}

function ArmsTableCard({ table }: { table: ArmsTable }) {
  return (
    <div className="card">
      <div style={{ fontSize: 13, color: '#445063', marginBottom: 10 }}>
        vs <code>{table.opponent}</code>, {table.pairs_per_arm} mirrored pairs per arm (score: pair
        score with its 95% interval; 0.5 is even)
      </div>
      <table style={{ borderCollapse: 'collapse', fontSize: 13, width: '100%' }}>
        <thead>
          <tr style={{ textAlign: 'left', color: '#6b7785' }}>
            <th style={CELL}>Arm</th>
            <th style={CELL}>Status</th>
            <th style={{ ...NUM, fontWeight: 600 }}>W / D / L</th>
            <th style={{ ...NUM, fontWeight: 600 }}>Score</th>
            <th style={{ ...NUM, fontWeight: 600 }}>Games</th>
            <th style={{ ...NUM, fontWeight: 600 }}>Time</th>
            <th style={{ ...NUM, fontWeight: 600 }}>Games/min</th>
            <th style={CELL}>Player</th>
          </tr>
        </thead>
        <tbody>
          {table.arms.map((a) => <ArmTableRow key={a.name} arm={a} />)}
        </tbody>
      </table>
    </div>
  );
}

export default function MatchArmsTab({ task, tag }: { task: string; tag: string | null }) {
  const active = useContext(TabActiveContext);
  const [table, setTable] = useState<ArmsTable | null>(null);

  const refetch = useCallback(async () => {
    if (!tag) {
      setTable(null);
      return;
    }
    setTable(await getJSON(`/api/match_arms/arms?task=${task}&tag=${encodeURIComponent(tag)}`));
  }, [task, tag]);

  useEffect(() => {
    if (!active) return;
    refetch().catch(() => {});
    const id = setInterval(() => refetch().catch(() => {}), POLL_MS);
    return () => clearInterval(id);
  }, [refetch, active]);

  return (
    <>
      {table ? <ArmsTableCard table={table} /> : <div className="card"><div style={EMPTY}>Loading…</div></div>}
      <FigureTab
        task={task} tag={tag} figure="match_arms"
        versionKey={VERSION_KEYS} emptyText="No round played yet."
      />
    </>
  );
}
