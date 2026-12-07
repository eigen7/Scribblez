import { describe, it, expect, vi } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import MatchArmsTab from '../components/MatchArmsTab';

// match_arms' Arms tab table against a canned /api/match_arms/arms: every
// declared arm gets a row -- a finished arm its W/D/L and score, the arm in
// play its running tally and pairs done, a pending arm only its name and spec.

vi.mock('../lib/api', () => ({
  getJSON: () => Promise.resolve({
    opponent: '--type=hastybot-endgame',
    pairs_per_arm: 200,
    arms: [
      {
        name: 'greedy', player_spec: '--type=greedy', status: 'done', games: 400, wins: 230,
        draws: 2, losses: 168, score: 0.5725, ci_half_width: 0.031, elapsed_s: 600,
      },
      {
        name: 'search', player_spec: '--type=greedy --search', status: 'partial', games: 50,
        wins: 30, draws: 0, losses: 20, score: 0.6, ci_half_width: 0.09, elapsed_s: 90,
        pairs_done: 25, pairs_total: 200,
      },
      { name: 'k10', player_spec: '--type=sim', status: 'pending' },
    ],
  }),
}));
// The chart under the table embeds bokehjs, which needs a real canvas.
vi.mock('../components/TrainingTabs', () => ({ FigureTab: () => null }));

describe('MatchArmsTab', () => {
  it('lists every declared arm with its result, tally, or nothing yet', async () => {
    render(<MatchArmsTab task="match_arms" tag="t" />);
    const greedy = (await screen.findByText('greedy')).closest('tr')!;
    expect(within(greedy).getByText('230 / 2 / 168')).toBeTruthy();
    expect(within(greedy).getByText('0.573 ± 0.031')).toBeTruthy();
    expect(within(greedy).getByText('done')).toBeTruthy();

    const search = screen.getByText('search').closest('tr')!;
    expect(within(search).getByText('25/200 pairs')).toBeTruthy();
    expect(within(search).getByText('30 / 0 / 20')).toBeTruthy();

    const pending = screen.getByText('k10').closest('tr')!;
    expect(within(pending).getByText('pending')).toBeTruthy();
    expect(within(pending).queryByText(/\//)).toBeNull();
  });
});
