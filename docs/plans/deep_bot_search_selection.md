# DeepBot: choosing the search's move through its deals' noise

**Status: proposed 2026-12-07; phase A, B1 and Match 1 read 2026-12-09, PR 1 landed (#591).** This revises how
[deep_bot.md](deep_bot.md)'s labeled-turn search (`sim/labeled_turn_search.h`)
picks the move DeepBot plays with `--search`. The search's lines and the
labels it records stay as they are. What each phase measures shapes the next
one. No pass or kill thresholds are fixed in advance.

**Decision.**

- **Pick by a posterior, not by the deals' raw mean.** Greedy's value of a
  candidate is a prior worth `n0` deals, and `n0 = σ² / τ²` is a ratio of two
  variances the search can measure, not a tuned constant. The race stops
  candidates by the same posterior.
- **Search about 25 candidates rather than 50**, if phase A confirms that
  little is lost.
- **Correct each line's value for the luck of its draws** (AIVAT, as
  [deep_bot_luck_correction.md](deep_bot_luck_correction.md) does for game
  results). The rater may read the best play each draw permits on the line's
  board, which the search can afford where self-play could not. **B1 found
  that no rater improves the pick** (below), so the search does not correct.
- **Search one ply at 64 deals.** Match 1 found two plies, at 64 deals or
  256, no stronger in play (below), and a 1-ply game costs about a third of
  a 2-ply one at the same deals. The second ply was there to see setup plays
  through to a concrete follow-up, which the value network's lexical
  blindness may miss; at these budgets real play does not credit it.

## Why

**The search loses to greedy.** In match_arms tag `deepbot-search-vs-hasty`
(`deep_bot` `mse-net-1` release 420, static equity's top 50 as candidates, 25
mirrored pairs a round against `hastybot-endgame`):

| Arm | Pairs | Score | Spread over the 700 games both played |
|---|---|---|---|
| greedy | 500 | 0.563 ± 0.023 | +1.1 |
| `--search` | 350 (stopped) | 0.464 ± 0.032 | −22.7 |

The arms play the same deals, and the two arms' games first differ at the
search's first move in over half of them, so the loss accrues turn by
turn.

**The cause is the deals' noise, not a bug or a bias.** The search values
each of 50 candidates over 16 deals at 2 plies and plays the best raw mean.
Measured at 40 of those first divergences, and at 40 turns sampled across
greedy's games:

- **Its pick is mostly noise.** Searching the same position with another
  seed picks the same move 22% of the time. Its pick is greedy's best 37% of
  the time, and often ranks 15th to 49th by greedy's value.
- **Signal and noise.** τ, the spread of the search's noise-free value about
  greedy's across a turn's candidates, is small against σ, a deal's noise in
  a candidate's value once the deal's common luck is removed (128 deals, no
  race):

  | Plies | τ | σ | `n0 = σ²/τ²` | τ² / (σ²/16) |
  |---|---|---|---|---|
  | 1 | 0.014 | 0.044 | 10 | 1.6 |
  | 2 | 0.016 | 0.083 | 26 | 0.6 |
  | 4 | 0.018 | 0.130 | 54 | 0.3 |

  At the openings τ is smaller still (0.008 at 2 plies, `n0` ≈ 93).
- **The race barely prunes.** At 3 standard errors a median of about 33 of
  50 candidates get all 16 deals, so the maximum is taken over about 33
  noisy means.
- **By the search's own values, the noise accounts for about half the
  loss.** Picking with half of 128 deals and scoring with the other half,
  the search as played loses 0.0048 of win probability a decision to
  greedy's best over phase A's 200 turns. Over the 10.4 turns a game the
  search plays with tiles in the bag, that is 0.05, against 0.095 ± 0.021
  measured on the same games (700, paired). At the 40 first divergences the
  loss is 0.0097 a decision, but 27 of those are a game's first or second
  move, where τ is smallest.
- **No sign of a bias.** The search's values match greedy's on average
  (offset 0.0002) and move one for one with them (slope 1.01 to 1.05 at 1,
  2 and 4 plies). Exchanges gain only 0.0012 on plays. The five bingos it
  passed up for 40 or more fewer points all used a blank, and the tool's
  searches of the same positions chose a bingo in 14 of 15 tries.
- **Less noise recovers the loss.** Searching greedy's best 4 at 64 deals
  each (no code change) on the tag's first 200 deals: 0.580, against greedy's
  0.517 and the search's 0.435. That is level with greedy, not clearly above
  it (score +0.062 ± 0.036, spread −8.3 ± 6.8).
- **In play the differences ran about twice what the values predict.** By
  the search's values the variant gains 0.0008 a decision over greedy
  (phase A's turns), about 0.01 a game, and so about 0.06 a game over the
  search. It scored 0.062 ± 0.036 above greedy and 0.145 ± 0.039 above the
  search. Each gap is 1.5 to 2 standard errors from its prediction. Chance
  would explain that, and so would a value network whose differences between
  moves are smaller than the real ones. Values that misjudge the search's own
  picks would not: the variant picks by those values and did better than
  they predict.

**The design was right for labels and wrong for play.**
[deep_bot_phase0_results.md](../deep_bot_phase0_results.md) found that the
move a labeled turn plays among near-ties is mostly chosen by the deals'
noise, and judged that those near-ties cost little. A label's noise averages
out over rows. A player that takes the maximum of 30-odd noisy means every
turn picks the luckiest candidate, not the best.

## The posterior pick

**The model.** Deal `j` of candidate `i` is valued `y_ij = μ_i + c_j + e_ij`:
`c_j` is the deal's luck common to every candidate (the opponent's rack, the
bag's order), and `e_ij` the candidate's own noise, variance σ². The prior on
`μ_i` is greedy's value `V_i` plus a turn-wide offset, with variance τ². The
measured slope of 1 is what lets `V_i` stand as the prior's center unscaled.

**The pick.** The posterior mean is greedy's value with the prior counted as
`n0 = σ² / τ²` deals:

    μ̂_i = (n0 · V_i + n · ȳ_i) / (n0 + n)

Candidates that got every deal share their deals, so the offset and the
deals' common luck are the same for all of them and drop out of the
comparison. A candidate needs evidence worth about `n0` deals to overturn
greedy's ranking.

**Its relation to PUCT and AlphaGo.** PUCT puts its prior into which moves
get visits and chooses by visit count. Here the race fixes each candidate's
deals, so the prior has to enter the estimate. The closest precedent is
AlphaGo's leaf evaluation, a fixed even mix of the value network and a
rollout's result. Here the mix is `n / (n0 + n)`, set per turn by measured
variances. Letting the posterior steer which candidates get more deals, the
PUCT-like half, is an open question below.

**Estimating σ and τ.**

- **σ** comes from each turn's own deals: the spread of `y_ij` about the
  deal's mean over the candidates that got it.
- **τ** is either estimated per turn, as the variance of `ȳ_i − V_i` over the
  candidates less the noise's share, or read from a table by plies and bag
  size measured offline. The per-turn estimate adapts to the position but is
  noisy over 25 candidates. Phase A compares the two.

**The race** compares posterior means and their posterior standard errors
in place of raw means, keeping its 3-sigma rule.

**What changes.** `LabeledSearch::best` becomes the posterior's pick. The
candidates' deals, the labels the search records, are unchanged.
`search_budget_tool --measure search`, which the Positions tab reads, reports
the raw pick beside the posterior's.

## How many candidates

Under the posterior, a candidate with a low prior can win only on strong
evidence, so the count is mainly a question of cost. Phase A measures 25
against 50 offline. Going lower would lean too hard on greedy's ranking to
find what greedy misses.

## Correcting the lines for the luck of their draws

**What luck reaches a line's value.** The cutoff values each player's leave
before its refill, so a refill after the last move is hidden from it and
needs no correction. The draws that do reach it:

- **the opponent's rack**, its leave drawn from the mover's belief and the
  rest from the bag. It is the same rack for every candidate in a deal, but
  how good it is depends on each candidate's board. It is a 1-ply line's only
  luck.
- **the mover's refill after its candidate**, at 2 plies. It differs by
  candidate, since each plays different tiles, and it feeds the mover's
  second move. The second ply adds about 72% of a 2-ply line's noise
  (0.083² against 0.044²).

A line's corrected value is its cutoff value less each draw's luck, the
rating of the actual draw less the mean rating of draws sampled as that draw
was made. The correction has mean zero for any rater that sees only what was
fixed before the draw, so it removes noise without moving the search's
expected values.

**The raters to compare:**

- **the baseline** (`WinTableDrawLuck`), the win table over the rack's leave
  value. It ignores the board, so its rating of the opponent's rack is nearly
  the same for every candidate and cancels between them. It can only help
  with the mover's refill.
- **the draw network**, which reads the board.
- **the win table at the drawer's lead plus the best play the draw permits**
  on the line's board, by score or by equity. It reads both the board and
  the words.

**Why the best play could pay here when it did not in self-play.**

- **It explains more.** In a 2-ply line, the mover's refill feeds the last
  move before the cutoff, and the opponent's rack feeds its reply. A draw's
  best play is close to what that move scores. In a game, the same refill's
  best play is one of about 11 plays still to come.
- **It runs on CPU the search leaves idle.** A best play costs a move
  generation, about 67 µs on HastyBot's path and far more for a rack with a
  blank. The search is bound by the GPU: the tool's 128-deal runs kept about
  4 of 28 cores busy. Cheap self-play is the reverse, with move generation
  and encoding a large share of a game's cost. B1's raters, built for
  measuring rather than speed, cost more than the search itself (below).
- **It needs fewer samples.** The sample mean adds `Var(rating) / N`, so N
  near 16 loses little. Drawing the samples with common random numbers across
  candidates makes most of that noise cancel in their comparisons.
- **The actual draw's moves are already generated** by the line's next ply.
  They can be reused only where the samples' best plays are computed exactly
  the same way.

**Where its samples come from.** The mover's refill samples from the line's
own bag. The opponent's rack samples as the deal made it: a leave drawn from
the belief, then the rest from the bag less that leave.

**The draw network with the best play as an input** would need a retrain
in a `deep_bot` tag. Training needs the feature only for the actual draw,
which is cheap; rating needs it for every sample, in self-play as well as in
the search. It is worth that only if the win table at the best play falls
well short of what the network could do with it, which phase B shows.

## Phases

- **A: calibrate offline, no code.**
  - **Data:** 200 turns, one per game of greedy's first 200 games in
    `deepbot-search-vs-hasty`. Each is searched over greedy's best 50 at 128
    deals with no race, at 1 and 2 plies, on the same turns and deals.
  - **The test:** pick with some of a turn's deals and score with the rest.
    It compares the raw pick, the posterior with τ per turn and with τ from a
    table by bag size, 16 and 32 deals, and 25 and 50 candidates.
  - **Its limit:** each depth is scored by its own values. The test ranks
    ways of picking at one depth. It cannot rank the depths or show that the
    search beats greedy in play; only games can.
  - **The reading** (`/workspace/mount/search-selection/phase_a`, 20 random
    splits a turn). Gain over greedy's pick in win probability a decision,
    over greedy's best 25:

    | Plies | Deals | Raw pick | Posterior, τ by bag | Posterior, τ per turn |
    |---|---|---|---|---|
    | 1 | 16 | −0.0007 | +0.0004 | +0.0002 |
    | 1 | 32 | +0.0003 | +0.0005 | +0.0005 |
    | 1 | 64 | +0.0007 | +0.0007 | +0.0007 |
    | 2 | 16 | −0.0043 | −0.0000 | +0.0003 |
    | 2 | 32 | −0.0014 | +0.0004 | +0.0007 |
    | 2 | 64 | +0.0003 | +0.0010 | +0.0013 |

    Standard errors are 0.0002 to 0.0006.
    - **The posterior removes the loss.** At 16 deals it is level with
      greedy at both depths, where the raw pick loses at 2 plies.
    - **The gain is small and grows slowly with deals.** At 64 deals the
      search gains about 0.001 a decision by its own values, near 0.01 of
      score a game: at 1 ply and at 2 alike, and in every bag range. Past 64
      deals, 2 plies keep gaining about 0.0005 a doubling (below).
    - **τ by bag size and τ per turn are level** within their errors. PR 1
      takes the table: a per-turn estimate from a race's first four deals
      is mostly noise, and the race needs τ then. The table belongs to the
      value network and is measured again for another.
    - **τ by bag** (50+, 20 to 49, 1 to 19 tiles): 0.0069, 0.0095 and
      0.0214 at 1 ply; 0.0087, 0.0123 and 0.0222 at 2. σ, measured per turn,
      carries the depth's difference: 0.036 to 0.051 at 1 ply, 0.073 to
      0.085 at 2.
    - **25 candidates pick as well as 50,** at half the cost.
    - **The posterior's race** spends 8.5 deals a candidate of 16 at 2
      plies, where the raw race spends 11.6 (6.8 against 7.7 at 1 ply), and
      gains as much as the posterior without a race.
    - **Why the gain is small: near its best, greedy agrees with the
      search.** The disagreement is heavy-tailed (kurtosis 35 to 62): about
      a fifth of candidates differ by an SD near 0.028, and the rest barely.
      The large differences are real, since they replicate across the
      halves at a correlation of 0.83 to 0.88. But they fall on moves greedy
      already rates well below its best. Of candidates within 0.03 of
      greedy's best, 1% (1 ply) and 4 to 6% (2 plies) differ by more than
      0.02, against 10 to 20% of the rest. A normal prior with τ from the
      whole spread therefore predicts five to ten times the gain measured.
      A heavy-tailed prior (a mixture of two normals) picks no better.
    - **The second ply has a signal of its own.** On the same deals, 13.7%
      of candidates' 2-ply values differ from their 1-ply values by more
      than 3 standard errors, against 0.3% by chance (a shift's SD about
      0.011). Among greedy's best 10, the largest shifts mostly favor
      candidates that keep strong tiles and give them a place on this board:
      a Z with spots made for it, a blank, a bingo-prone six-tile leave on a
      board with lanes. That is the lexical foresight the second ply is
      there for. Near greedy's best the shifts are small, though: their SD is
      0.005 to 0.008 within 0.03 of the best, and about 1% exceed +0.02. They
      break near-ties rather than overturn clear choices. Whether that wins
      games is for the matches.
  - **Past 64 deals** (`/workspace/mount/search-selection/deals512`): the
    same 200 turns at 2 plies, greedy's best 25 at 512 deals, split into
    halves of 256. Cost is deals a turn against the search as matched in
    `deepbot-search-vs-hasty` (50 candidates raced to 16 deals: 545), with
    the race as the test models it:

    | Deals | Raw pick | Posterior, τ by bag | Posterior + race: deals a candidate | Cost |
    |---|---|---|---|---|
    | 16 | −0.0052 | −0.0001 | 8.5 | 0.4× |
    | 32 | −0.0019 | +0.0002 | 13.6 | 0.6× |
    | 64 | −0.0002 | +0.0007 | 22.3 | 1.0× |
    | 128 | +0.0010 | +0.0012 | 36.0 | 1.7× |
    | 256 | +0.0015 | +0.0016 | 57.1 | 2.6× |

    Standard errors are 0.0002 to 0.0004.
    - **Still climbing at 256 deals,** by about 0.0005 a doubling past 32,
      and in every bag range. At 256 deals the search gains about 0.017 of
      score a game by its own values. Where it levels off is not measured:
      picks at 1024 deals need 2048-deal searches.
    - **The posterior's race keeps the full gain at every count,** and holds
      256 deals to 2.6 times the matched search's cost.
    - **The prior matters less as deals grow:** by 256 deals the raw pick
      nearly catches up (0.0015 against 0.0016), since the deals then
      outweigh `n0` (15 to 73).
    - **The 64-deal readings agree** (+0.0007 here, +0.0010 in phase A, with
      most deals shared).
  - **The moves each ply values** (`/workspace/mount/search-selection/ply_moves`):
    the same turns and candidates at 2 plies and 256 deals, with each ply's
    mover valuing static equity's top 20 or top 10 rather than its top 50.
    Each setting picks with its own deals, and every pick is scored on deals
    256 to 511 of the 512-deal run above, which values the top 50:

    | Deals | Top 50 | Top 20 | Top 10 |
    |---|---|---|---|
    | 16 | −0.0000 | −0.0000 | −0.0001 |
    | 32 | +0.0002 | +0.0002 | +0.0003 |
    | 64 | +0.0006 | +0.0006 | +0.0006 |
    | 128 | +0.0011 | +0.0010 | +0.0010 |
    | 256 | +0.0017 | +0.0012 | +0.0013 |
    | Value-network calls a line | 96 | 39 | 20 |

    Standard errors are 0.0002 to 0.0004.
    - **Ten moves a ply pick as well as 50, deal for deal, through 128
      deals,** at a fifth of the value-network calls. At 256 deals they fall
      behind by 0.0004 ± 0.0002.
    - **At equal calls, fewer moves and more deals win.** The top 10 at 256
      deals gains 0.0006 ± 0.0002 more than the top 50 at 64, and ties the
      top 50 at 128 with less than half its calls.
    - **So the moves a line considers are not what limits the search;** its
      deals are. Valuing every legal move would mainly buy speed. Wall time
      was not measured: the runs shared the machine with Match 1.
- **PR 1: the posterior pick and race,** with τ by bag size at 2 plies'
  values and 25 candidates.
- **Match 1 (David launches):** the posterior search against greedy
  directly: 1 ply and 2 plies at 64 deals, and 2 plies at 256. Mirrored pairs cancel the deals' luck there, and "stronger than
  greedy" is the question. By the search's own values the gain is 0.01 of
  score at 64 deals and 0.017 at 256, which a match of a few thousand games
  barely resolves. A match tests three other things:
  - that the posterior search is not worse than greedy in real play;
  - whether real play credits the second ply's lexical foresight more than
    the cutoff's values do;
  - the values' scale in play. If the search gains about twice what its
    values predict, as the top-4 variant did, the value network's
    differences between moves are smaller than the real ones, and the
    gains measured here are about doubled in play. If it loses where its values say it is level,
    its values misjudge its own picks.

  Read 2026-12-09 (tag `match_arms/search-posterior-vs-greedy`, release 420
  against itself greedy, 1,000 mirrored pairs an arm, 95% intervals; all
  three arms on the same deals):

  | Arm | Score against greedy | Spread | Minutes a round of 50 games |
  |---|---|---|---|
  | 1 ply, 64 deals | 0.522 ± 0.017 | +3.2 ± 3.1 | about 1.8 |
  | 2 plies, 64 deals | 0.513 ± 0.016 | −0.3 ± 3.1 | about 6 |
  | 2 plies, 256 deals | 0.516 ± 0.017 | +1.7 ± 3.2 | about 15 |

  Minutes are the local slot's (28 threads), on a machine shared with the
  sweeps above, so only their ratios mean much. Paired on the same deals:

  | Difference | Score | Games that never diverged |
  |---|---|---|
  | 2 plies at 64 less 1 ply at 64 | −0.009 ± 0.022 | 105 |
  | 2 plies at 256 less 1 ply at 64 | −0.007 ± 0.022 | 99 |
  | 2 plies at 256 less 2 plies at 64 | +0.002 ± 0.021 | 174 |

  - **The search beats greedy, by about what its values predict.** Every arm
    scores above 0.5, and the 2-ply arms land where the values put them
    (0.01 at 64 deals, 0.017 at 256). Twice that, the top-4 variant's
    reading, is not ruled out: the arms share their deals, so pooling them
    narrows the interval little.
  - **The arms are level with one another.** Four times the deals is
    predicted to add about 0.007, a third of what 1,000 pairs resolve, and
    the match finds +0.002. Resolving it would take about ten times the
    pairs.
  - **Real play does not credit the second ply's foresight** beyond its
    values: it is at best level with 1 ply, at three times the price.
- **B1: measure the raters** (#594; `/workspace/mount/search-selection/b1`).
  The same 200 turns, greedy's best 25 at 128 deals: at 2 plies with each
  line's lucks, and at 1 ply on the same deals. Each luck is rated against
  16 samples and against 64. The share of σ² each rater removes, with 64:

  | Rater | 2 plies | 2 plies, fitted | 1 ply |
  |---|---|---|---|
  | table | 13% | 13% | 0% |
  | draw network | 15% | 16% | −2% |
  | best score | 16% | 26% | 44% |
  | best equity | 23% | 30% | 49% |
  | all four, fitted | | 38% | 51% |

  σ before correction is 0.079 at 2 plies and 0.042 at 1. "Fitted" weights
  each luck by least squares on the noise rather than by 1.
  - **The raters that read the board remove the most.** At 1 ply best
    equity halves σ², so a corrected deal counts as two. Table and network
    remove nothing there: they rate the opponent's fill alike for every
    candidate, so the deals already cancel it, as expected. At 2 plies the
    fitted weights favor them on the mover's refill (1.1 to 1.2) and best
    equity on the opponent's fill (1.1). Sixteen samples remove nearly as
    much as 64. τ is unchanged, as the correction's zero mean promises.
  - **None improves the pick.** Picking with corrected deals and scoring
    with the other half uncorrected, the gain over the uncorrected pick is
    at most +0.0002 ± 0.0002, for every rater, at 16, 32 and 64 deals and at
    both depths. With the gain past 64 deals, removing 38% of σ² would be
    worth about 0.0003 a decision if the noise it removes were spread evenly
    over candidates.
  - **It is not.** The pick turns on the candidates near greedy's best,
    whose lines already share most of their luck through the common deals:
    a deal's noise in a candidate's difference from greedy's best has an SD
    of 0.052 at 2 plies within 0.01 of the best, against 0.16 beyond 0.1.
    The corrections remove a quarter to two thirds of that difference's
    variance beyond 0.03, but add to it within 0.01: all four fitted add
    14% at 2 plies and 21% at 1, and best equity alone multiplies it by 2.6
    at 2 plies. Weights fitted by distance from greedy's best gain
    +0.0003 ± 0.0002 at 2 plies and 64 deals, and nothing at 1.
  - **Its cost:** every rater with 64 samples took 4.5 ms a line (28 threads,
    alongside Match 1), 1.5 times the search's own 2.9 ms a line in the same
    run. The best plays dominate: every play of 65 racks, for each of a
    line's two draws, with each play's equity.
- **B2, the correction in the search, is not built.** It would correct the
  comparisons the pick does not need and blur the ones it does.
- **C: the depth.** The two depths are compared in matches at equal cost,
  where a 1-ply deal costs about half a 2-ply one. Phase A's first look at
  the second ply's own signal is above; checking whether the lines'
  follow-ups use the spots needs the lines' moves, which the tool does not
  yet write.

## Open questions

- **Allocation by the posterior,** the PUCT-like half: deals go to the
  candidates that could still be best, in place of the race's fixed
  doublings.
- **The search's price.** It costs about 130 times greedy per game (7.1 s
  a game against 0.054 s, 28 threads). Each phase
  shows how much of its ceiling the noise was hiding.
- **Where the gain levels off** past 256 deals. Match 1 found the values'
  scale in play about right, so the gain past 64 deals is the small one the
  values show, and buying it with deals is dear; a cheaper line, valuing
  every move in one pass of an action-value network (#596), is the other way
  to buy it.
