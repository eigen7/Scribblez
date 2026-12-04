# DeepBot: correcting game results for the luck of the draw

**Status: proposed 2026-12-04, not built.** This is the follow-up that
[deep_bot_cheap_self_play.md](deep_bot_cheap_self_play.md) names, and it
replaces that plan's sketch, which valued the drawer's next decision with the
leaf. What each phase measures shapes the next one. No pass or kill
thresholds are fixed in advance.

**Decision.** At every draw, the generator scores how lucky the draw was:
- a value function rates the actual draw;
- the same function rates N draws sampled from the true bag;
- the draw's luck is the difference between that rating and the samples'
  mean.

The leaf's value target becomes the game's result minus the luck of every
draw its row could not see. Two value functions do the rating:
- **a baseline from the win table and the leave table**, which needs no
  training;
- **a draw network**, a small head over a shared trunk, so a single forward
  pass rates all N draws.

The network has to beat the baseline.

## Why

Cheap self-play trains the leaf on game results. A close game's result varies
by about 0.45 around its expected value, and most of that is the tiles drawn
after the row's position. Subtracting what the draws contributed leaves the
targets' mean unchanged, because each luck term has mean zero. It cuts their
variance by however much of the outcome the value function attributes to the
draws. This is the idea of AIVAT (Burch et al., 2018), applied to Scrabble's
only chance events, the draws.

The correction costs no leaf evaluations, and cheap games stay cheap.

## The correction

**A draw event** is a refill (`Game::refill_rack`, whose drawn tiles the turn
record already keeps as `drawn`).
- It covers the refill after a play, the replacements of an exchange (drawn
  before the exchanged tiles rejoin the bag, as the engine does it), and
  each player's opening rack.
- A refill that takes the whole bag has one possible outcome, so its luck is
  exactly zero. No special case is needed at the end of the bag, and no
  events follow it.

**A draw's luck.** Let the drawer draw `k` tiles from bag `B`, a value
function `V` rate the actual draw `d`, and `s_1, …, s_N` be draws of `k` tiles
sampled uniformly from `B`:

    luck = V(d) − (1/N) Σ V(s_i)

Each luck term has mean zero, for any `V`, under four conditions:
1. **The samples come from the true bag:** the tiles actually in it at the
   refill, which excludes the opponent's rack. The generator holds the bag.
   The drawer's view of the unseen tiles is the wrong pool.
2. **`V` sees only what was fixed before the draw, plus the draw:** board,
   both racks, bag contents and scores. It must not see the bag's remaining
   order, which decides the later draws.
3. **`V` was not trained on the game it corrects.** A network fit to a game's
   outcome partly memorizes that game's luck, and would then cancel some of
   the game's real signal along with it. A release's network trains only on
   generations before the ones it plays, as the leaf already does.

4. **One function rates the actual draw and every sample.** Nothing may
   reach the actual draw's rating that a sample's doesn't get computed the
   same way. That includes any part of the network shared across the draws:
   if the trunk saw the actual draw, every sample's rating would carry it,
   and the difference would no longer have mean zero.

`V`'s quality only changes how much variance goes. Randomness that is never
corrected, such as an exploratory move, just stays in the target.

**A row's correction.** The leaf's row for turn `t` is the position after
`t`'s move, from the mover's side. It holds both players' leaves but neither
refill, so the draws it cannot see are:
- the mover's refill after `t`'s move;
- the opponent's refill after turn `t − 1`, or their opening rack at turn 0;
- every refill after those.

Each luck term is from the drawer's side. The mover's terms enter with a plus
sign and the opponent's with a minus sign, since the opponent's expected score
is one minus the mover's. The corrected target is

    y_t = result − w × Σ ± luck

where `w` is a weight in [0, 1]. Any fixed multiple of a zero-mean term is
still zero mean, so `w` trades nothing in bias: 0 turns the correction off,
and 1 is full strength.

The opponent's refill after `t − 1` is a valid term, because the mover's move
at `t` doesn't depend on it. The mover never sees the opponent's rack.

## Where it runs: the generator

The `Game` computes each refill's luck as it happens, because:
- it holds the true bag, with no replay needed;
- it computes each term once per game, however often the trainer samples
  that game's rows;
- generators scale across machines, while the trainer is one process.

Agents never see the bag, so this sits in the game loop, not in an agent. Its
value functions are process singletons (`nn::SharedRegistry`), like the
leaf's service.

**The `.luck` sidecar** files the terms beside each `.slog`, as `.belief` and
`.prefilter` do:
- per game, per refill: the turn, the drawer, the number of tiles drawn, and
  the luck from the drawer's side under each value function the release had;
- the header names the functions and the release that made them.

Chunks from before the sidecar existed lack it, so it is an optional chunk
sidecar. The loader reads such rows uncorrected.

## The baseline: the win table over the rack's leave value

**The rack's value.** Macondo's leave table, which HastyBot's static equity
already reads, values leaves of up to 6 tiles (`kLeaveArraysMaxLength`). A
refilled rack has 7, so its value is the mean of the table's values over its
seven 6-tile sub-leaves. A rack shorter than 7 (the bag ran low) gets its own
leave value.

**From equity to win probability: the win table** (`sim/win_pct_table.h`),
which already maps a spread and the tiles unseen to a win probability, with
`win_table_feature` building its cell from a spread and a leave. The drawer's
rating is the table at:
- the drawer's lead after its move, plus the rack's value;
- the tiles the drawer can't see after the draw: the bag plus the opponent's
  rack.

The table's cell is for the side to move, and after a refill the opponent
moves next, so the rating ignores the tempo. That costs some variance
reduction and no bias, since the rating is one fixed function.

The table already captures why the same equity matters more in a close game:
its spread rows flatten toward the extremes. It is Macondo's bundled table
(`WinPctTable::macondo_default`), fixed for the run, so condition 3 holds
trivially, and the baseline exists from the first generation.

The baseline is board-blind. It can't see that a Q is dead on this board, or
that the S hooks are gone. That is the room the network has to show it
fills.

## The draw network

**Its target:** the drawer's expected result right after the draw, with full
information. That is the best `V` for this purpose: the closer `V` comes to
the true expected outcome after the draw, the more variance the correction
removes.

**Its inputs**, all fixed before the draw or by it:
- **the context:** the board after the drawer's move, the drawer's leave, the
  opponent's full rack, the bag's contents before the draw, the scores, and
  the opponent to move;
- **the draw:** the drawn tiles' 27 counts. The rack is the leave plus these,
  and the bag after the draw is the bag before minus these.
- **the draw's lexical facts**, computed the same way for the actual draw and
  every sample (condition 4). Whether a rack bingos is a discrete lexical
  fact that a network won't infer from 27 counts, and it is worth about 50
  points. The word map (`lexicon/word_map.h`) answers it with hash lookups
  on the rack's letter multiset, no move generation:
  - whether the rack anagrams to a 7-letter word;
  - whether the rack plus some letter on the board anagrams to an 8-letter
    word, ignoring whether it fits there;
  - a blank expands to each of the 26 letters.

  That is a few dozen lookups per draw without a blank and about a thousand
  with one: microseconds. Placement is left to the trunk, which sees the
  board's open lanes.

**Its shape: a trunk over the context and a head over each draw.** The trunk
never sees the actual draw (condition 4): it is the context alone, and the
actual draw is just one more row of the head's batch.
- The trunk runs once per refill. The head, a small MLP over the trunk's
  embedding and the draw's counts, runs for the actual draw and the N
  samples.
- One call with N + 1 draws is one forward pass.
- About 21 refills per game. At N = 64 that is about 21 trunk passes and 1.4K
  head passes per game, so the trunk need not be small. It costs about what
  21 leaf evaluations do, against the game's ~1K.

**Serving:** a new model family on `NeuralNet<Spec>` and TensorRT, with its
ONNX export and a case in `py/tools/gpu_parity.py`. It has a shared batching
service like the leaf's, so concurrent games' refills batch together.

**Training:** a third unit in the `deep_bot` trainer, beside the leaf and the
leave model.
- Rows: one per refill event in the window, the actual draw only.
- Target: the drawer's game result.
- It is released with the others, so generation `g`'s network trained only on
  generations before `g`.
- The first release has no network. Until one exists, generators write the
  baseline's terms alone; the baseline needs nothing from a release.

## Training on corrected targets

**The loss.** A corrected target is an expected score that can fall outside
[0, 1]: a player who won despite poor draws scores above 1. Win/draw/loss
cross-entropy can't take that.
- **Mean squared error** on the leaf's expected score, P(W) + ½P(D), has the
  corrected target's mean as its minimizer for any real target. The value
  loss becomes this when the correction is on.
- **Binary cross-entropy** has the same minimizer but no lower bound on a
  target outside [0, 1], so one extreme row could saturate its prediction.
- **Draws** are rare, so the head trains through its expected-score
  projection. Whether a small weight of the raw result's cross-entropy should
  stay, to shape the draw probability, is an open question.

**The params:**
- `leaf_luck`: none, baseline or network;
- `leaf_luck_weight`: `w`.

If the network is asked for but a chunk only has baseline terms, the loader
falls back to the baseline. A chunk with no `.luck` trains uncorrected.

**The other heads** (score difference, ownership, going out) keep their raw
targets. The score difference could take the same correction with its own `V`,
measured in points, if the value correction pays off.

## Measuring it

Every correction leaves the targets' mean unchanged, so **the variance of the
corrected targets ranks the value functions directly.** The trainer reports
it per generation, in the generation record, over the window's eligible rows:
- `luck_var_raw`: the variance of the raw targets;
- `luck_var_baseline` and `luck_var_network`: the variance under each
  correction at `w` = 1.

The network has to come in below the baseline. Their gap shows how much the
board and the opponent's rack add beyond rack quality.

Lower target variance is the means; a stronger leaf is the end. A match run
between leaves trained with and without the correction, at equal games, is
what answers that.

## Phases

1. **The sidecar and the baseline.**
   - the `Game`'s refill hook and samples from the true bag;
   - the `.luck` sidecar;
   - the loader's correction and the mean-squared-error value loss;
   - the variance metrics.

   It checks the whole pipeline before any new model exists. The first
   reading: the baseline's variance against the raw targets', on a few
   hundred games.
2. **The draw network:** the model family, its export and parity, the
   batched service in the generators, and its trainer unit. Generators write
   both functions' terms, and the variance metrics compare them.
3. **Training on it:** a run with `leaf_luck=network`, compared against one
   without the correction at equal games.

## Open questions

- **N.** The sample mean's noise adds variance `Var(V) / N` per term, and
  the head is cheap, so N can be large. A short draw (one to three tiles)
  could instead enumerate its distinct draws exactly, with hypergeometric
  weights.
- **A placement-aware rating.** The best move's score needs a move
  generation per draw, about 67 µs on HastyBot's word-map path. At N = 64 that is about 90 ms of CPU a
  game, likely more than the rest of a cheap game. Condition 4 rules out
  giving it to the actual draw alone, but two ratings can split the
  samples:

      luck = [V₁(d) − mean over N of V₁] + [(V₂ − V₁)(d) − mean over M of (V₂ − V₁)]

  `V₁` is the network without move generation, over N samples. `V₂` adds the
  best move's score, over a few `M`. Each bracket has mean zero, and the
  second has little variance when `V₂` is close to `V₁`. Worth trying only if
  the lexical facts leave a clear gap.
- **`w`**, and whether to ramp it up as the network improves.
- **The network's target:** the raw result, or the result corrected by the
  previous release's terms. The latter is still unbiased and has less noise
  to fit.
- **A small raw cross-entropy weight** beside the mean-squared-error value
  loss.
- **The trunk's size**, now that it runs once per refill rather than once per
  draw.
