# DeepBot phase 0: the search budget's measurements

**Measured 2026-12-02** for phase 0 of [plans/deep_bot.md](plans/deep_bot.md#phases):
the legal-move counts that price a greedy turn, the spread of the cutoff value
from one deal to the next, and the value network's throughput. They set the
first values of `k`, `R`, `K` and `p`.

## Setup

- **Positions:** value_net `v1`'s 2,000 held-out games, HastyBot
  self-play (`holdout/seed1-games2000`). Only turns with tiles in the bag are
  measured: the turns DeepBot plays with its value network.
- **Models:** the `v1` value network at generation 362 (the width-64
  transformer, format version 3), and the rack inference model `v1` at
  generation 292, as `v1` pins it.
- **Tool:** `engine/apps/search_budget_tool.cpp`, summarized by
  `py/scripts/deep_bot/search_budget_report.py`:

  ```
  search_budget_tool --measure moves --slog-dir $H --out moves.jsonl
  search_budget_tool --measure spread --slog-dir $H --value-model $VALUE \
    --rack-inference $RACK --out spread.jsonl
  search_budget_tool --measure throughput --slog-dir $H --games 50 \
    --batch-sizes 128 256 512 1024 2048 4096 8192 --value-model $VALUE \
    --out throughput.jsonl
  python -m scripts.deep_bot.search_budget_report --moves moves.jsonl \
    --spread spread.jsonl --throughput throughput.jsonl
  ```

## Legal moves per turn

A greedy turn values every legal move, plays and exchanges, so this is its
cost in leaf evaluations. Over 40,356 turns, about 20 per game:

| Turns | Share | p10 | p25 | Median | p75 | p90 | p99 | Mean | Max |
|---|---|---|---|---|---|---|---|---|---|
| All | 100% | 240 | 356 | 552 | 931 | 2,950 | 9,967 | 1,199 | 60,727 |
| No blank on the rack | 84.6% | 226 | 328 | 484 | 709 | 977 | 1,660 | 558 | 3,362 |
| One blank | 14.9% | 1,608 | 2,396 | 3,692 | 5,594 | 7,838 | 13,362 | 4,318 | 25,001 |
| Two blanks | 0.5% | 5,752 | 8,792 | 13,778 | 19,843 | 27,975 | 50,659 | 15,666 | 60,727 |

- **A game's greedy turns cost about 24K evaluations** (mean 24,196, median
  22,902). The plan's estimate of 22 × 500 ≈ 11K took the median for the mean.
- **Racks with a blank are 15% of the turns and 61% of the evaluations.**
  Exchanges are 8%.

## The cutoff value's spread

At one random turn per game (2,000 turns), each of static equity's top 10
moves was valued over 32 deals at `k` = 0, 2 and 4 plies:

- **A deal** seats the opponent's leave as DeepBot draws it from the mover's
  belief, and shuffles the rest of the unseen tiles by its own seed. Deal *i*
  is the same for every candidate and every `k`, so the values are paired.
- **The plies are HastyBot's,** on both sides. The plan's plies are greedy
  turns under the belief-mode value network, which phase 3 builds; the spread
  under them may differ.
- **The cutoff** is the value network in known mode, or the exact result where
  the game ended first. A bag emptied within the plies is played out by
  HastyBot, where the plan would solve it; both give each deal a 0 or a 1.
- **`k` = 0** is the leaf right after the candidate, as DeepBot values
  candidates today: only the opponent's leave varies.

"SD" is a candidate's standard deviation across its deals, as a root mean
square over the candidates. "Diff SD" is the same for a candidate's difference
from the top static-equity candidate in the same deal, which is what a race
compares. "Ended" is the share of deals that ended before the cutoff.

| Turns | n | `k` | SD | Diff SD | Ended | Variance of a mean of 6 deals |
|---|---|---|---|---|---|---|
| All | 2,000 | 0 | 0.039 | 0.012 | 0% | 0.0003 |
| All | 2,000 | 2 | 0.153 | 0.149 | 10% | 0.0039 |
| All | 2,000 | 4 | 0.211 | 0.220 | 19% | 0.0074 |
| Bag 50+ | 793 | 2 | 0.126 | 0.102 | 0% | 0.0027 |
| Bag 50+ | 793 | 4 | 0.177 | 0.160 | 0% | 0.0052 |
| Bag 20–49 | 740 | 2 | 0.139 | 0.121 | 0% | 0.0032 |
| Bag 20–49 | 740 | 4 | 0.199 | 0.196 | 1% | 0.0066 |
| Bag 1–19 | 467 | 2 | 0.206 | 0.233 | 43% | 0.0071 |
| Bag 1–19 | 467 | 4 | 0.274 | 0.322 | 82% | 0.0125 |

- **The plan's guess of 0.15 at `k` = 2 holds.** Six deals leave a variance of
  about 0.004, against about 0.25 for a game result.
- **`k` = 4 nearly doubles the variance** (0.211² against 0.153²), on top of
  twice the evaluations in the plies.
- **Pairing helps less after the plies.** At `k` = 0 a difference's spread is
  a third of a value's. At `k` ≥ 2 it is about the same as a value's: the
  candidates' values in one deal correlate at about 0.5, since the boards and
  replies diverge.

**The search cannot tell the top candidates apart.** Within static equity's
top 10, the median gap between the best and second-best candidate is 0.009 at
`k` = 0, where the deals' noise is small. With 32 deals, the gap between the
best and second-best means is under one standard error of their difference in
52% of turns at `k` = 2 and 62% at `k` = 4. Resolving a gap of 0.01 to one
standard error would take about 220 deals per candidate at `k` = 2. So:
- **The move a labeled turn plays** is, among near-ties, mostly chosen by the
  deals' noise. Those near-ties cost little.
- **Its rows' targets** are unbiased apart from the value network's own
  error, so the noise averages out over rows. A row at six deals still carries
  about 1/60 of a game result's variance. But one row's noise (SD 0.06) is
  larger than the spread among the top 10's values at a turn (median SD 0.018
  at `k` = 0), so the ranking the siblings teach comes from many turns, not
  from one.
- **Racing** drops only candidates clearly behind. With near-ties common, many
  candidates stay in the race, and `R` per candidate stays high for them.

## Value network throughput

Evaluations a second through DeepBot's route: host leaves (a board, both
leaves, the scores) encoded on the device, then the network under TensorRT
FP16 (`sim/rollout_values.h`'s `predict_wld`). The leaves are every legal
move's at one turn of each of 50 games, 48,659 in all; each batch size is its
own plan, with that many rows a call. Another container's job held the GPU at
about 30% throughout; two runs agreed to within 10%:

| Rows a call | Run 1 | Run 2 |
|---|---|---|
| 128 | 115K | 107K |
| 256 | 111K | 106K |
| 512 | 88K | 87K |
| 1,024 | 62K | 57K |
| 2,048 | 58K | 54K |
| 4,096 | 58K | 53K |
| 8,192 | 56K | 53K |

- **Small calls are twice as fast per evaluation.** A greedy turn's own
  legal moves (median 552) are a call of that size. Above 1,024 rows the plan
  is tuned at 1,024 (`ValueNetSpec::kOptRows`), and the rate stays flat. Why
  small calls win was not profiled; activations that stay in the GPU's L2
  cache are the likely reason, since this model is bound by memory traffic
  ([value_net_results.md](value_net_results.md#throughput-why-the-model-is-this-small)).
- **DeepBot calls the value network with up to 4,096 rows**
  (`DeepBot::Params::value_rows`), which this measurement puts at about half
  the rate of 256.
- **Building the host leaves** (`make_rollout_start` for each move) runs at
  about 130K a second on one thread, so a few threads keep the network fed.

At about 100K evaluations a second, a game's greedy turns (24K) take about a
quarter of a second of the GPU.

## What this changes in the plan

- **The greedy turns cost about twice the plan's figure,** so they are nearly
  half a game's cost at one labeled turn per game, not a quarter. At the
  plan's 70M evaluations per generation, `k` = 2 and 50 candidates per search,
  a game costs about 24K + 30K evaluations, for about 1,300 games a
  generation instead of 1,700.
- **Blank racks are where a prefilter on the greedy turns saves the most:**
  61% of their evaluations. The plan's greedy turns have no prefilter, so a
  non-neural stump over a blank's designations would be the first to
  measure; the prefilter research's counts say what it misses.
- **Calls of about 256 rows,** not 4,096: the greedy player's natural batch
  is one turn's legal moves, and that is also the fast size. DeepBot's
  `value_rows` default could move now; a match's games a second would show
  what it buys end to end.
- **`k` = 2 is the starting point.** `k` = 4 doubles the plies' cost and
  nearly doubles the variance; what it buys is less of the value network's
  bias, which this measurement cannot see.
