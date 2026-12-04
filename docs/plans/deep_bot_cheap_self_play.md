# DeepBot: cheap self-play on game results

**Status: proposed 2026-12-04, not built.** This revises the self-play of
[deep_bot.md](deep_bot.md), whose phases 0-6 are built. What each step
measures shapes the next one. No pass or kill thresholds are fixed in
advance.

**Decision.** Make each game as cheap as possible and train the value network on
game results, in four parts:

- **Normal turns value static equity's top 50** with the value network, not
  every legal move.
- **No labeled turns.** Self-play no longer searches. The value network's
  target is the game's result, as in AlphaZero.
- **Each game explores, then plays greedy.** Its first few plies are drawn from
  the value network's best moves with a temperature. Training rows start at the
  last exploratory ply, so every row's future is greedy play.
- **The prefilter dataset comes from an observation-only test** on a random
  share of turns. The value network values every legal move, and the game still
  plays the top-50 move.

A follow-up plan will reduce the game results' noise by correcting for the
luck of the draw (see the end of this document).

## Why

**The search costs far more than it returns.** Phase 4 measured a search at
about 59K leaf evaluations. A game's greedy turns cost about 24K, valuing
every legal move. At one labeled turn per game, self-play fell from 4.7 games
a second to 1.2, and the search took about 70% of the evaluations.

**What the search bought, and the cheaper source of each:**
- *A better move played at the labeled turn.* It changes one turn a game. Its
  only effect on training is a slightly better game result for the rows
  before it.
- *Lower-variance targets.* A search line's value varies by about 0.12 from
  one deal to the next, against about 0.45 for a close game's result. But
  game results cost nothing, and a game at top 50 costs about 1K evaluations.
  Many more positions with noisier targets is the bet here. The luck
  correction is the cheaper way to cut the noise.
- *Rows for moves not played.* Greedy self-play only trains on moves the value
  network already likes, so a move it undervalues is never played and never
  corrected. An exploratory ply provides such rows for free: its move is drawn
  with a temperature, and its row's target is the game result after greedy play
  from there.

**Top 50 loses almost nothing.** In phase 5's first reading (200 games of
release 32), the value network's best was outside static equity's top 50 at
1.4% of turns. The mean shortfall was 0.000055 of win probability.

## Self-play

**A normal turn** values static equity's top 50 (`candidates=50`) with the
value network in belief mode and plays the best. That is at most 50
evaluations, about 1K a game, against about 24K at every legal move.
- The value network stops being the whole cost. CPU move generation, row
  encoding (about 71K rows a second per thread) and the rack inference call
  each turn take a larger share.
- Phase 1 below measures the speed rather than predicting it.

**Exploration.** Each game's first `explore_plies` plies are exploratory.
`explore_plies` is drawn per game from an exponential distribution, as the
random opening's length is today (`pick_random_opening_plies`,
`--random-opening-mean`).
- **The move:** drawn from the value network's best `explore_moves` among the
  turn's top 50, with probabilities proportional to `exp(value / explore_temperature)`,
  the value in win probability.
- **Why not uniformly random, as the random opening plays:** the rack
  inference model reads each move as evidence about the mover's rack. It
  learned that from players who play near their best. A uniformly random move,
  often a two-tile play or an odd exchange, would leave the opponent's belief
  wrong for turns afterwards. The belief is an input to the rows that follow,
  and the rack model also trains on these games. A temperature over the
  value network's few best keeps the moves plausible.
- **Board realism matters less than in Go.** A Scrabble position after a
  middling move is still a position real games reach.

**Training rows start at the last exploratory ply.** The existing
`GameMetadata::eligible_begin` already means this for the random opening: the
turn of the last random ply, whose post-move position is the first that only
agent play follows.
- The row at that turn is the exploratory move's post-move position, so it
  trains a move the value network may not prefer, against the result of greedy
  play from there.
- Every later row has a fully greedy future.
- Rows before it are dropped: their futures contain exploratory moves.
- The rack model's rows, and the `.belief` sidecar's entries (indexed from
  `eligible_begin`), follow the same region.

The game asks the agent for its exploratory move instead of playing a uniform
one. `eligible_begin` is recorded as it is now.

**Row sampling is unchanged:** `value_turns_per_game` turns per game per
generation from the eligible region (default 5 over a 4-generation window).
The region starts after the exploration, so early turns are slightly
underweighted: a turn is in a game's region only if exploration ended by then.
With a mean of a few plies this matters only in the opening.

## The prefilter dataset

The prefilter research of deep_bot.md ("The prefilter as research") still needs
turns at which the value network values every legal move. Normal turns no
longer do, so a separate test provides them.

**The test.** Each turn is a test turn with probability
`prefilter_probability`, drawn independently of exploration. A default of
1/21 gives about one per game.
- **Observation only.** The value network values every legal move to find the
  prefilter record, but the turn plays its normal move: the top-50 move, or
  the exploratory draw. Self-play stays one policy, and a miss is recorded
  without changing the game.
- **Not tied to the exploration's turns.** Where exploration ends is a
  training choice, and the research should sample turns as it needs.
- **Records keep whether the game was still exploring**, so the research can
  set aside the turns that greedy play didn't reach.

**Positions with very many legal moves.** This is a research dataset, not
training data, so the test may skip or narrow such positions. Each record
says what was done.
- **A rack with both blanks:** no test. Such racks reach ~20,000 legal moves,
  and they are a small share of turns.
- **The blank rule:** the value network doesn't value a move that uses a blank
  and scores 40 or more points below the turn's highest-scoring move.
  - Static equity's rank `A` is still over every legal move, as a real
    prefilter would see them. Ranking costs no leaf evaluations, so only the
    value network's set shrinks.
  - The rule assumes the value network's best is never such a move. It gives up
    40 points and the blank's leave value together, so this is plausible, but
    the dataset cannot show where it fails. A one-off check reruns phase 5's
    200-game reading with the rule and compares the best moves.

**The record** (`agent/prefilter_turn.h`, the `.prefilter` sidecar) gains:
- `valued`, the number of moves the value network valued, beside `legal`;
- whether the turn was exploratory.

The trainer's summaries (`prefilter_miss_k<K>`, `prefilter_shortfall_k<K>`,
`prefilter/gen_<g>.json`) are unchanged.

**The kept misses** are now the games whose test found the value network's best
outside static equity's top 50 (`prefilter_keep_k`, default 50, was 10).
- At 1.4% of tested turns and one test per game, that is about 1.4% of games.
- Today the trainer keeps whole 200-game chunks. A chunk would still average
  about three misses, so it would keep nearly everything.
- Instead, each generation's missed games are written into a `.slog` of their
  own, with their entries of the `.forgone`, `.belief` and `.prefilter`
  sidecars, under `data/prefilter_misses/gen_<g>/`. That is a few hundred KB
  a generation, against about 20 MB of chunks.

## What goes and what stays

**Goes:**
- self-play labeling: DeepBot's `--label-probability` and labeled turns,
  `MoveDecision::search`, the game's labeled turns and the `.labels`
  sidecar (`data/label_log.h`);
- the searched rows: the loader's `read_labels` and `rows_per_labeled_turn`,
  `BlockDecoder::decode_searched`, the `searched` target, and the value
  network's masking of searched rows;
- the workload's `label_probability`, `leaf_rows_per_labeled_turn` and
  `leaf_result_mix`.

**Stays:**
- the labeled-turn search (`sim/labeled_turn_search.h`), which the
  Positions tab's search columns run at the known positions (phase 6b). The
  workload's `search_*` params become those columns' settings alone.
- optional chunk sidecars, which `.prefilter` uses.
- the soft win/draw/loss loss, which equals the old loss on game results
  and which the luck correction may use.

**A live tag needs its params migrated** (`py/scripts/migrate_tag_params.py`
`--drop`). v1's stored params name the dropped ones. Any `.labels` already
in its chunks become stray files that nothing reads.

## Follow-up: correcting for the luck of the draw

Planned in [deep_bot_luck_correction.md](deep_bot_luck_correction.md): the
generator rates each draw against draws sampled from the true bag, with a
leave-table baseline and then a draw network, and the value network trains on
the result minus the luck of the draws its row could not see. It replaces this
plan's first sketch, which rated a draw by the value network's estimate at the
drawer's next decision. That cost about 4K leaf evaluations a game.

## Phases

1. **Cheap self-play:** `candidates=50`, exploration with the first trainable
   row at its end, and labeling removed. Measure games a second, the value
   network's share of the time, and where the rest goes.
   - **Built.** Labeling is removed (scz#569). The game's random opening asks
     each agent for its exploratory move (`Agent::exploratory_move`, uniformly
     random by default), and DeepBot draws it among its `explore_moves` best
     values at `explore_temperature`. `deep_bot` self-play opens with
     `explore_plies_mean` such plies (default 4), and its DeepBot values
     static equity's top 50 (`candidates=50`).
   - **Speed**, self-play of release 32 of the `deep_bot` tag v1 on one
     machine: about 73 games a second at the defaults, against 4.2 for the
     every-legal-move player in the same conditions. Varying the candidates
     gives 156 games a second at 10 and 40 at 100. That is about 0.2 ms a game
     per candidate, the value network's ~100K evaluations a second, so at 50
     the value network is about three quarters of the time. The CPU is mostly
     idle: about 5 of 28 cores busy.
   - **Exploration:** in 3,000 games, 31% had no exploratory ply after the
     first, and 0.4% explored past their whole eligible region and were
     dropped, as a rounded exponential of mean 4 predicts.
2. **The prefilter test:** the per-turn test with the two-blank skip and the
   blank rule, the record's new fields, and the missed games as their own
   `.slog`. Check the blank rule against phase 5's 200-game reading.
   - **Built.** DeepBot's `--prefilter-probability` and
     `--prefilter-keep-k` (`deep_bot`'s `prefilter_probability`, default
     0.048, and `prefilter_keep_k`, now 50), in self-play only. A test turn
     values every legal move separately from its normal candidates, so the
     move played is unchanged. The record gains `valued` and `exploring`
     (`.prefilter` version 2). The `.slog` writer writes the games whose
     best ranked beyond the cutoff again under the chunk's
     `prefilter_misses/`, and the generator delivers them with their
     sidecars to `data/prefilter_misses/`; the trainer no longer copies
     chunks.
   - **Reading**, 1,000 self-play games of release 32 of v1 at the defaults:
     1,033 tests in 642 games, 47 games a second against 73 without tests.
     The blank rule left 61% of the legal moves valued. The best was outside
     static equity's top 50 at 2.0% of tests (2.5% of the non-exploratory
     ones; none of the 195 exploratory ones). The misses `.slog` held 21
     games in 13 KB, against 630 KB for the chunk. The mean shortfall at
     `K` = 50 was 0.00057, but three turns (0.31, 0.10, 0.09) make most of
     it: without them it is 0.00008, near phase 5's 0.000055.
   - **The blank rule against every legal move**, 300 games valuing every legal
     move: the value network's best was a move the rule skips at 3 of 6,386
     turns, one of them on a rack with both blanks, which the test skips
     anyway. The other two ranked 300th and 175th in static equity, so the rule
     loses about one in fifty of the misses beyond the top 50. Racks with one
     blank averaged 3,884 legal moves, of which the rule kept 1,390.
3. **A run** of the cheap self-play, launched by hand from a `deep_bot` tag.
4. **The luck correction**, planned in
   [deep_bot_luck_correction.md](deep_bot_luck_correction.md).

## Open questions

- **`explore_plies`' mean, `explore_moves` and `explore_temperature`.** They
  trade wider coverage of moves the value network doesn't prefer against
  beliefs and positions further from greedy play.
- **Rows per game.** Rows from the same game share one result's noise. Once
  games are cheap, more games with fewer rows each may train better per row.
- **v1's flat strength** over 30 releases is unexplained. Without
  exploration or the luck correction, v1 was this design: greedy self-play on
  game results. One suspicion is that each release's averaged weights still
  carry the run's starting point. If the cheap run is also flat, telling that
  apart from noisy targets needs that suspicion checked.
- **What the Positions tab's search columns measure** now that the value
  network trains on game results. Its target is greedy self-play played out to
  the end, which the search approximates for two plies. Greedy play-outs to
  the end would match it, at about 1K evaluations per play-out.
