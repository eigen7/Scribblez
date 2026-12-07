import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import AppPrefilter from '../AppPrefilter';
import { PrefilterData, PrefilterMove, PrefilterPosition } from '../lib/prefilterTypes';

// A one-tile move laying its last letter at row 7 of `col`.
function move(name: string, rank: number, value: number | null, best: number, col = 7): PrefilterMove {
  return {
    move: name,
    display: name,
    tiles: [{ row: 7, col, letter: name[name.length - 1], isBlank: false }],
    equity_rank: rank,
    score: 12,
    equity: 20 - rank / 10,
    value,
    shortfall: value === null ? null : best - value,
  };
}

function position(name: string, shortfall: number, exploring = false): PrefilterPosition {
  const best = 0.6;
  return {
    name, release: 41, turn: 9, mover: 0, rack: 'ABCDEFG', opp_rack_count: 7,
    scores: [150, 140], bag_size: 30, played: 'C3 OUT',
    board: Array.from({ length: 15 }, () => Array<string | null>(15).fill(null)),
    last_move: null, legal: 300, valued: 290, exploring,
    record_best_rank: 120, best_rank: 120,
    record_shortfall: { '5': 0.05, '10': 0.04, '20': 0.03, '50': shortfall, '100': 0 },
    outside: [move('C3 OUT', 120, best, best), move('D4 FAR', 200, 0.55, best, 3)],
    top: [move('H8 TOP', 1, 0.52, best, 5), move('H8 TWO', 2, best - shortfall, best, 9), move('B2 BLANK', 3, null, best)],
  };
}

const DATA: PrefilterData = {
  tag: 'mse-net-1',
  keep_k: 50,
  bonuses: Array.from({ length: 15 }, () => Array<string | null>(15).fill(null)),
  tile_scores: { A: 1 },
  positions: [position('small', 0.002), position('decided', 0.0), position('large', 0.04, true)],
};

const factMoves = () => [...document.querySelectorAll('.survey-stats-move')].map((el) => el.textContent);

describe('AppPrefilter', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '#');
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve({ ok: true, json: () => Promise.resolve(DATA) })));
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('opens on the value network best beside the best of the top K, hiding decided games', async () => {
    render(<AppPrefilter />);
    await waitFor(() => expect(screen.getByText(/1 \/ 2 \(of 3\) · small/)).toBeInTheDocument());
    expect(factMoves()).toEqual(['C3 OUT', 'H8 TWO']);
    expect(screen.getByText(/best at equity #120/)).toBeInTheDocument();
    expect(screen.getByText(/top 50 short by 0.20 pts/)).toBeInTheDocument();
    // The best of the top K is starred; the played move is marked; the blank
    // rule's move shows no value.
    expect(screen.getByRole('button', { name: /H8 TWO/ })).toHaveTextContent('★');
    expect(screen.getByRole('button', { name: /C3 OUT/ })).toHaveTextContent('●');
    expect(screen.getByRole('button', { name: /B2 BLANK/ })).toHaveTextContent('blank rule');
  });

  it('orders by shortfall and filters exploratory moves', async () => {
    render(<AppPrefilter />);
    await screen.findByText(/· small/);
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'shortfall' } });
    expect(screen.getByText(/1 \/ 2 \(of 3\) · large/)).toBeInTheDocument();
    expect(screen.getByText(/· exploratory move/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('checkbox'));
    expect(screen.getByText(/1 \/ 1 \(of 3\) · small/)).toBeInTheDocument();
    expect(window.location.hash).toContain('order=shortfall');
    expect(window.location.hash).toContain('explore=hide');
  });

  it('steps the selection in the list last clicked with ↑/↓', async () => {
    render(<AppPrefilter />);
    fireEvent.click(await screen.findByRole('button', { name: /H8 TOP/ }));
    fireEvent.keyDown(window, { key: 'ArrowDown' });
    expect(factMoves()).toEqual(['C3 OUT', 'H8 TWO']);
    fireEvent.click(screen.getByRole('button', { name: /D4 FAR/ }));
    fireEvent.keyDown(window, { key: 'ArrowUp' });
    expect(factMoves()).toEqual(['C3 OUT', 'H8 TWO']);
  });
});
