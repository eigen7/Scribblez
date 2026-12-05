# DeepBot: correcting game results for the luck of the draw

**Status: proposed 2026-12-04, not built.** This is the follow-up that
[deep_bot_cheap_self_play.md](deep_bot_cheap_self_play.md) names, and it
replaces that plan's sketch, which valued the drawer's next decision with the
value network. What each phase measures shapes the next one. No pass or kill
thresholds are fixed in advance.

**Decision.** At every draw, the generator scores how lucky the draw was:
- a value function rates the actual draw;
- the same function rates N draws sampled from the true bag;
- the draw's luck is the difference between that rating and the samples'
  mean.

The value network's target becomes the game's result minus the luck of every
draw its row could not see. Two value functions do the rating:
- **a baseline from the win table and the leave table**, which needs no
  training;
- **a draw network**, a small head over a shared trunk, so a single forward
  pass rates all N draws.

The network has to beat the baseline.

## Why

Cheap self-play trains the value network on game results. A close game's result
varies by about 0.45 around its expected value, and most of that is the tiles
drawn after the row's position. Subtracting what the draws contributed leaves
the targets' mean unchanged, because each luck term has mean zero. It cuts
their variance by however much of the outcome the value function attributes to
the draws. This is the idea of AIVAT (Burch et al., 2018), applied to
Scrabble's only chance events, the draws.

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
   generations before the ones it plays, as the value network already does.

4. **One function rates the actual draw and every sample.** Nothing may
   reach the actual draw's rating that a sample's doesn't get computed the
   same way. That includes any part of the network shared across the draws:
   if the trunk saw the actual draw, every sample's rating would carry it,
   and the difference would no longer have mean zero.

`V`'s quality only changes how much variance goes. Randomness that is never
corrected, such as an exploratory move, just stays in the target.

**A row's correction.** The value network's row for turn `t` is the position
after `t`'s move, from the mover's side. It holds both players' leaves but
neither refill, so the draws it cannot see are:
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
value network's service.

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
service like the value network's, so concurrent games' refills batch together.

**Training:** a third unit in the `deep_bot` trainer, beside the value network
and the rack model.
- Rows: one per refill event in the window, the actual draw only.
- Target: the drawer's game result.
- It is released with the others, so generation `g`'s network trained only on
  generations before `g`.
- Release 0's network rates as the baseline does: its residual head starts
  at zero. A release without one, as a tag's from before the unit existed,
  gets the baseline's terms alone; the baseline needs nothing from a release.

## Training on corrected targets

**The loss.** A corrected target is an expected score that can fall outside
[0, 1]: a player who won despite poor draws scores above 1. Win/draw/loss
cross-entropy can't take that.
- **Mean squared error** on the value network's expected score, P(W) + ½P(D),
  has the corrected target's mean as its minimizer for any real target. The
  value loss becomes this when the correction is on.
- **Binary cross-entropy** has the same minimizer but no lower bound on a
  target outside [0, 1], so one extreme row could saturate its prediction.
- **Draws** are rare, so the head trains through its expected-score
  projection. Whether a small weight of the raw result's cross-entropy should
  stay, to shape the draw probability, is an open question.

**The params:**
- `value_luck`: none, baseline or network;
- `value_luck_weight`: `w`.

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

Lower target variance is the means; a stronger value network is the end. A
match run between value networks trained with and without the correction, at
equal games, is what answers that.

## Phases

1. **The sidecar and the baseline.**
   - the `Game`'s refill hook and samples from the true bag;
   - the `.luck` sidecar;
   - the loader's correction and the mean-squared-error value loss;
   - the variance metrics.

   It checks the whole pipeline before any new model exists. The first
   reading: the baseline's variance against the raw targets', on a few
   hundred games.
   - **Engine side built:** `Game::set_draw_luck` with the baseline rater
     (`sim/win_table_draw_luck.h`), the `.luck` sidecar (`data/luck_log.h`),
     `play_game --luck-samples`, and the loader's per-row `luck` target, the
     signed sum of the refills a row cannot see (`luck_of_row`). Rating the
     refills costs about 4% of self-play's speed at 64 samples.
   - **First reading**, 3,000 self-play games of `deep_bot` v2's release 27
     at its self-play settings, 60,503 value network rows: the expected-score
     target's variance falls from 0.249 to 0.225 at `w` = 1, 9.7% removed.
     The luck's mean is 0.0000 (standard error 0.0005). The weight that
     minimizes the variance is 1.22, which removes 10.1%. A row's luck has
     an SD of 0.13 (median magnitude 0.06, 90th percentile 0.23), and 32% of
     the corrected targets fall outside [0, 1].
   - **Training side built:** the value network's `wld_loss` (`cross_entropy`,
     or `expected_score_mse`, which the correction needs) and `luck_weight`,
     two params so a comparison can change the targets alone; `deep_bot`'s
     `luck_samples` (default 64, so chunks carry `.luck` from now on),
     `value_wld_loss` and `value_luck_weight` (default 0, the correction
     off); and the trainer's held-out `value_eval_target_var_raw`,
     `value_eval_target_var_luck` and `value_eval_luck_noise_cut_min`.
   - **The noise it removes:** the model's squared error against the raw
     results bounds their noise variance from above, and the correction
     lowers it by exactly the noise variance it removes, so the two errors'
     relative gap is a lower bound on the share of the noise removed. On
     3,000 fresh games scored by v2's value network at release 27: 0.128
     raw, 0.106 corrected, at least 17% of the noise removed, against 3.6%
     more time per game.
2. **The draw network:** the model family, its export and parity, the
   batched service in the generators, and its trainer unit. Generators write
   both functions' terms, and the variance metrics compare them.
   - **2a, measured offline first:** the loader's `draw_value` task, one row
     per refill after a turn (`training/draw_value_task.h`: the context as a
     value network row with the opponent's whole rack for their leave, the
     drawn counts, the bag, the drawer's result); the model
     (`draw_net/model.py`: the value network's trunk, started from a tag's
     value network, and a head over each draw's counts); and
     `scripts.draw_net.offline_eval`, which trains it on a tag's window,
     writes its luck into copies of held-out games' `.luck` (the opening
     racks keep the baseline's) and scores both through the trainer's read.
   - **First reading**, v2's window (6 generations, 474K rows) and 3,000
     held-out games of release 27: the network removes at least 13.7% of the
     targets' noise after 2 epochs and 14.6% after 6, against the
     baseline's 18.8%. The two raters' luck correlates at 0.70 per refill.
     At each one's best weight the network removes 6.8% of the target
     variance and the baseline 9.8%; both together, at their best weights,
     10.5%. The network's training loss flattens (0.424, 0.414, then 0.410
     by the sixth epoch), so it is not short of epochs: on this data it
     reads the draw less well than the leave table does.
   - **Two changes, on the same data, 4 epochs each:**
     - *Residual:* the head learns a correction to the baseline's logit
       (`draw_net/baseline.py`, the engine's rater in numpy, whose luck
       correlates with the engine's at 0.984 per refill, the two sampling
       different draws), its last layer starting at zero. It removes at
       least **24.3%** of the noise against the baseline's 18.8%.
     - *Tile tokens:* each drawn tile also reads its kind's register token
       from the transformer trunk's final layer, so a draw's
       representation depends on the board. On top of the residual: 24.3%
       again, nothing added.
   - **2b, serving built:** the export and `nn::DrawValueSpec` with a TensorRT
     parity test for both trunks (#578); `ServedDrawNet`, batching game
     threads' refills into one engine call per pack, behind
     `WinTableDrawLuck`, which rates the same 64 samples by both raters and
     files both lucks (`.luck` version 2's `network` column, NaN where it
     did not rate; version 1 still reads); `play_game --luck-model`; and the
     loader's `luck_network` target, the network's luck where it rated a
     refill and the baseline's elsewhere, which `value_luck_source` picks.
     A test checks that the context served from the live game is the
     training row's, bit for bit.
   - **End to end:** the residual model trained as above, exported, and
     served in 3,000 fresh self-play games of release 27: at least **27.3%**
     of the noise removed against the baseline's 19.3% on the same games,
     the openings now rated by the network too. Self-play ran at 82 games a
     second with both raters.
   - **2c, trained in `deep_bot` (built):** the draw network is the
     trainer's third unit (`draw_net/unit.py`), released as `draw.onnx`
     beside the other two. It has no seed of its own: a new one takes the
     value network's seed's shape, optimizer and trunk under a zeroed head,
     so release 0's rates exactly as the baseline does; a tag seeded from a
     `deep_bot` tag takes that tag's draw network. It trains one epoch a
     generation on its window's refills (`draw_window`,
     `draw_turns_per_game`, `draw_lr`), and the generators pass
     `--luck-model` with each release that holds one. A tag checkpointed
     before the unit existed resumes with a new one, and its older releases
     rate by the baseline alone. The trainer scores it each generation:
     `draw_eval_logloss` beside the baseline's.
   - **Continuous, on v2:** trained on generations 23 to 26 as the trainer
     would, from v2's release 27, about 8 s an epoch at the full window. On
     2,000 fresh games of release 27 it removes at least 21.9% of the noise
     against the baseline's 16.3%.
3. **Training on it:** a run with `value_luck=network`, compared against one
   without the correction at equal games.

## Open questions

- **N.** The sample mean's noise adds variance `Var(V) / N` per term, and
  the head is cheap, so N can be large. A short draw (one to three tiles)
  could instead enumerate its distinct draws exactly, with hypergeometric
  weights.
- **`w`**, and whether to ramp it up as the network improves.
- **The network's target:** the raw result, or the result corrected by the
  previous release's terms. The latter is still unbiased and has less noise
  to fit.
- **A small raw cross-entropy weight** beside the mean-squared-error value
  loss.
- **The trunk's size**, now that it runs once per refill rather than once per
  draw.
