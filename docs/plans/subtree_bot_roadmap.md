# SubtreeBot: the order of the remaining work

**Status: proposed 2026-11-15, not built.** This orders what remains of
[subtree_bot.md](subtree_bot.md)'s build order, and replaces the order of its steps
11 to 13. Its measurements inform the next step; no pass or kill thresholds
are fixed in advance.

**Decision.** Mature the agent whose sims use mechanical replies before the
one that searches Bob's reply, then make Bob's reply a learned policy.

- **First, the `hasty` agent,** which is Macondo's BestBot in outline with
  our parts in it: brought level with BestBot on the last turn, its parts
  measured one at a time, and advanced by [generations](subtree_bot_generations.md).
- **Then the policy as Bob's reply** inside the sims: a transformer, trained
  on the pools, which should learn to block a setup because the pools' labels
  reward the block.
- **Bob's subtree, the evidence store, steering and the learned budget
  wait** until those are mature.

## Why

- **The `hasty` agent is already the cheap one and the generating one.** It
  plays a game against HastyBot in 1.8 seconds of one laptop GPU and wins 62%
  of 300; against BestBot it stands 28 to 27 over 55 games, which says only
  that it is not far off. Bob's subtree costs seconds a turn.
- **The subtree's reply is too noisy to train or measure against today.** At
  20 racks a second run of the subtree agrees with the first at 45% of racks,
  no more often than HastyBot's move does ([build order](subtree_bot.md#build-order),
  step 10).
- **What the subtree is for is Bob's informed reply:** above all, that he
  blocks a setup. Under the `hasty` reply Bob never blocks on purpose, so the
  agent overvalues a setup against an opponent who would. A policy that
  blocks gives the sims the same correction for one network call.
- **Nothing carries what one candidate's sims learn to another** in the
  `hasty` agent: the candidates share their deals, which pairs their noise,
  and the screen's ranking, and no more. The store was to do that. Until it
  is built, what transfers is what the networks learn across positions.

## The agent beside BestBot

| | BestBot | SubtreeBot, `hasty` reply | Switch in SubtreeBot today |
|---|---|---|---|
| Candidates | static equity's top 40, or 80 late | every legal move but the pass, screened by 100 raced rollouts, the best 10 (32 late) kept | `--screen-rollouts 0` |
| Opponent's rack | drawn uniformly | a leave from the rack inference model, the rest drawn | omit the model |
| Rollout | 5 plies, or to the end late | 2 plies | none: the kernel's depth is fixed |
| Value at the rollout's end | Macondo's win table | the value network | none |
| Stopping and the pick | Macondo's rule every 128 iterations; the highest mean win probability | racing in rounds; the likeliest best | `--race 0` |
| A play that empties the bag | with one tile in the bag, the turn is solved exactly | the endgame solver makes Bob's reply | `--endgame-reply-budget 0` |
| Rollouts run on | the CPU | the GPU | |

Depth and the leaf are tangled: the value network is what lets the rollout
stop at two plies. The last turn is measured: at the 149 blind spots with one
tile in the bag, the `hasty` agent's picks won 0.255 of the bag's draws with
HastyBot making Bob's reply to a play that empties the bag, where the best
play wins 0.346, and win 0.324 with the endgame solver making it.

## The parts, measured

Step 2 of [the order](#the-order), 2026-11-16. The `hasty` agent with the
endgame solver's replies (`subtreebot-endgame`, value network `v1` generation
1049, rack inference model `v1` generation 292) against itself with one
part off: 1,000 mirrored pairs a match on the dev laptop, 28 threads. The
win rate and spread are the full agent's, with standard errors over pairs.

| Part off | What the variant does instead | Full agent's win rate | Full agent's spread | Games a second |
|---|---|---|---|---|
| Rack inference | draws Bob's rack uniformly | 49.98% ± 0.83 | -0.1 ± 1.6 | 0.29 |
| The screen (`--screen-rollouts 0`) | sims static equity's top 10, or 32 late | 48.70% ± 0.83 | -7.7 ± 1.5 | 0.46 |
| The race (`--race 0`) | gives every survivor all 1,000 rollouts; the screen still races | 50.75% ± 0.80 | +2.0 ± 1.5 | 0.17 |

A match's games a second count both seats, so they mix the two agents.

- **Mirrored pairs pay between two SubtreeBots.** A pair's two games correlate
  at -0.44 to -0.48 in the win and -0.57 to -0.63 in the spread, so the
  win rate's standard error is 0.8 points where 2,000 unpaired games give
  1.1.
- **Rack inference shows no effect.** The model is the standalone tag's,
  trained on HastyBot's games, and here it reads SubtreeBot's moves. The loop
  retrains it on SubtreeBot's, so the match is read again on a release.
- **The screen shows no gain in wins, and costs 7.7 points of spread.** It
  is also most of a turn's GPU time: from the two rates, a seat's turns
  cost about 1.7 s a game with the screen and 0.45 s without. At the
  [blind spots](subtree_bot.md#the-screen-at-the-root) the screen is what
  finds the moves outside equity's top 10; in games those finds have not
  turned into wins. That fits the reading that hasty sims overvalue what
  the screen brings in, a setup or a fish that an opponent who searches
  answers, and it fits a win-probability pick giving up points when its
  candidates are not all high scorers. Neither is established. The match
  is read again under the `policy` reply (step 5), where Bob blocks.
- **The race is a saving and nothing else:** the same strength at 0.29
  games a second against 0.17.

The screen stays in the generating agent for now. It is where the
[policy's pools](subtree_bot_generations.md#self-play-writes-the-pools) come
from, and the pools must hold the moves equity ranks low for the policy to
learn one: by the pools' labels, equity's top 8 miss the best move a
quarter of the time late in the game ([Candidates](subtree_bot.md#candidates)).
What the match prices is the alternative: without the screen the same GPU
plays between three and four times the games.

**Wins against HastyBot without spread.** Over the 300 games of 2026-11-14
the agent won 186, by 66 points on average, and lost 114, by 106. Of the 79
games decided by 30 points or fewer it won 63. That is the shape a pick by
win probability gives: the smaller, surer lead when ahead, and when behind
the line with a chance, which loses by more when it fails.

## The order

Each step names what it measures.

1. **An exact last turn under the `hasty` reply.** Built 2026-11-15: the
   endgame solver makes Bob's reply to a candidate that empties the bag, as
   it does under `subtree` ([When Alice's move empties the
   bag](subtree_bot.md#when-alices-move-empties-the-bag), with its numbers).
   `subtreebot-endgame --peg 1`, BestBot's pre-endgame solver, is exact for the
   turn with one tile in the bag and too slow to play with, a median of 86
   seconds a turn. *Measure:* the picks at the 149 positions against the
   pre-endgame solver's ranks (`blind_spot_picks.py --peg-ranks`), and the
   seconds a turn.
2. **The parts, one at a time, with today's switches.** Measured
   2026-11-16: [The parts, measured](#the-parts-measured). The agent against
   itself with one part off: the rack inference model, the screen, the
   race. Also here: why the agent wins 62% of its games against HastyBot at
   a mean spread near zero. *Measure:* each match's win rate and spread.
3. **Generations under the `hasty` reply:**
   [subtree_bot_generations.md](subtree_bot_generations.md), its seven steps.
   *Measure:* as that plan lists, the matches against HastyBot and release 0
   among them.
4. **The policy as a transformer.** Its form is chosen offline, on the
   `policy_set` workload and a `subtree_bot` tag's self-played pools, so it can
   overlap step 3; the chosen form then seeds a tag and trains every
   generation. See [The policy](#the-policy). *Measure:* its
   cross-entropy on its own training pools against the floor; held out, how
   often its top move is the pool's best and its regret, against static
   equity's, overall and on the turns where the pool's best is not equity's
   top move; how it splits its mass between near-twin moves; its replies at
   known setups with Bob to move; and PolicyBot against HastyBot.
5. **The policy as Bob's reply:** a `policy` reply model, in the sims of the
   screen's survivors. See [The policy reply](#the-policy-reply). *Measure:*
   policy evaluations a second on the device and the seconds a turn; the
   agent against the `hasty` agent; and the picks at the known positions
   where the answer turns on Bob's reply.
6. **Generations under the `policy` reply.** The generating agent takes it
   up, and the policy each release carries is then played. *Measure:* the
   loop's matches, with a release of the `hasty` line as a second fixed
   opponent.

When time allows, in no fixed order:

- **Depth and the leaf as switches.** Step 5 breaks the rollout into stages
  with a network call between them, after which a rollout of more plies and
  a win-table leaf are parameters. They complete step 2's table.
- **The luck correction** over kept match games
  ([the matches](subtree_bot_generations.md#the-matches)). Step 2's matches look
  for effects of a point or two, where it would pay soonest.
- **A convolutional trunk under the policy,** on step 4's readings and step
  5's speed.
- **A match against BestBot** on a release, on idle cores.

Waiting, with their designs as [subtree_bot.md](subtree_bot.md) has them: Bob's
subtree in the generating agent and the root correction head (the end of its
step 11), the store input (step 12), steering and the learned budget (step
13), and the `alice-subtree` reply. The subtree stays in the agent as it is,
and reads the known positions beside the agent being matured.

### The continuation heads while the store waits

The ownership, points, going-out and end-of-game heads
([The search network](subtree_bot.md#the-search-network)) predict what a sim's
maps will show, so that the store can hold what the sims found beyond the
prediction. With the store waiting, nothing reads them in play: only Bob's
subtree asks a sim for its maps.

- **They stay, as auxiliary targets,** which is how KataGo uses its
  ownership head. The value network trains and exports them; the policy
  trains them (`lambda_continuation`) and does not export them. The loop's
  releases keep training both, so the prior the store's residuals are taken
  against exists, at the current release, whenever the store is taken up.
- **Whether they help the heads the agent reads is unmeasured,** for either
  network. Step 4 reads it for the policy with an arm at
  `lambda_continuation = 0`. The value network's arm, its four map and
  end-of-game weights at 0, is run with the value network's next experiment.
- **The store as an input to Bob's policy** is subtree_bot.md's design as it
  stands: the search network is the policy with a store-attention block.
  Under the `policy` reply it needs no second reply at a rack. The racks
  differ, so their top moves do, and what one rack's reply showed informs
  the policy at the next rack: the race's first round runs on the prior and
  the later rounds read the store. A reply no rack's prior picks is reached
  by sampling some racks' replies from the policy, at the same one
  evaluation a rack.
- **Its evidence has to be Bob's.** [Each side's items stay on their
  side](subtree_bot.md#the-evidence-store): Alice's sims run with her actual
  rack, and a Bob who read their outcomes would learn what she holds. With
  his subtree gone there are no sims from his side, so each rollout would
  carry a second continuation after his reply, her rack drawn from his
  belief: a mechanical move and a leaf call more, and no policy call.

## The policy

Today's policy (`policy_set`, form 3) is a convolutional board trunk, 128
channels by 8 blocks, with each candidate embedded against the board tokens,
attending into them once, and read by a linear logit. It ties static equity:
PolicyBot went 208 to 189 against HastyBot. It underfits its own labels, a
training cross-entropy of 2.40 against a floor of 1.59 where equity's softmax
scores 3.10, so more pools alone will not fix it. The shelved greedy form
could not rank near-top moves at all, with labels whose split-half
reliability was 0.82 to 0.88.

A block is a near-top distinction that binds three things: what the opponent
probably holds, one square, and a candidate's footprint. That is a lookup by
content, which attention does directly. Where the project has measured
outputs tied to squares, the transformer trunk beat the convolutional one at
every placement head (`position_eval`, 2026-09-04, at equal generations);
the two tied on the value network's win probability
([results](../value_net_results.md)), a scalar that does not see
such cases.

So the policy becomes a transformer first, and a convolutional trunk is
tried under it later:

- **The board trunk** is `position_eval`'s transformer trunk, with its 27
  tile-supply tokens, behind the `policy_set` workload's trunk param.
- **The candidates are tokens** that attend to the board and supply tokens
  through several layers, in place of one cross-attention. How a candidate
  is presented, and whether candidates see each other, are the open design
  questions: [Presenting a candidate](#presenting-a-candidate) and
  [Candidates that see each other](#candidates-that-see-each-other).
- **The opponent-rack input** stays the chooser's belief about the
  opponent's rack, so that after a setup the belief's tell (she kept the F)
  is in front of the model.
- **The labels are the agent's decision at its own turn:** the pool's `q`,
  the chance the move is the sim's best, with the survivors' labels taken
  from the turn's sims and not the screen ([Self-play writes the
  pools](subtree_bot_generations.md#self-play-writes-the-pools)). Under the
  `hasty` reply that is ten times the rollouts on the near-top moves, where
  the policy is weakest, and the endgame solver's value for a play that
  empties the bag. Under the `policy` reply the survivors' sims have the
  opponent reply by one release's policy, so the next release's policy
  prices its own setups against an opponent who blocks. The screen's labels
  alone would price them against HastyBot in every generation. Learning to
  block does not wait on this: the screen's labels already reward it, as
  the next point says.
- **Until self-play writes them** (the loop's steps 3 and 4, and the
  `policy_set` tags), a pool is the pool tool's: the screen's sims and no
  more. There a block still scores well at a position after a setup, since
  the rollouts in which it is not blocked have the opponent cash it. Setups
  are rare in HastyBot's games, and commoner in SubtreeBot's.

The subtree's reply is not the reference for whether the policy blocks: it
is too noisy at the racks it runs. The pools are, and the known setups.

**Offline is for choosing the form only.** A tag's policy has its seed's
architecture, so a new form needs a seed, which the `policy_set` workload
trains; and comparing forms needs the same pools for every arm. Until the
generating agent replies by the policy (step 6), the policy does not affect
the games, so nothing waits on this. The arms train on a tag's self-played
pools where there are enough, for the turn's labels: `policy_set` tag `v1`
has the screen's alone, on HastyBot's games. A seed is trained far enough to
choose the form, not to convergence.

### Presenting a candidate

The pools are long-tailed. Over 445 self-played pools (2026-11-16) the median
holds 500 candidates, the 99th percentile 2,650 and the largest 3,710, from
23,075 legal moves before the blank prune. So what is computed for every
candidate has to cost the same however long the pool is.

- **The full afterstate,** the board with the move played and its
  cross-checks, through the trunk: nothing for the network to unpack, and a
  trunk pass per candidate. As Bob's reply the policy scores about 10,000
  racks a turn, each over his top `K` moves; at `K` = 8 and the 62,000
  positions a second of the small trunk timed
  [below](#the-policy-reply), that is over a second a turn where the whole
  turn takes about a fifth of one today. It is trained as one offline arm,
  for the ceiling the cheaper forms are read against.
- **A compact code** (start square, direction, tiles, the cross-checks'
  delta as one vector) is about what today's policy has, and it leaves the
  network to unpack the code. That form ties static equity.
- **The delta in the board's own vocabulary** is the form to build. The
  trunk runs once per position. A candidate is a token per square it
  changes, the squares it covers and those whose cross-checks change,
  typically 10 to 25: each the square's position embedding plus its new
  content, from the board encoder's own embedding tables. They attend to
  the board and supply tokens through a few layers and pool to a logit. A
  changed square reads as a board square with new contents, at a few layers
  over about 20 tokens a candidate in place of the trunk's depth over about
  250.

### Candidates that see each other

The target is a property of the set. A move's chance of being the best
depends on whether a slightly better twin is in the pool, and a scorer that
sees one candidate at a time can say so only through the size of its logit:
to split two twins 98 to 2 it needs a gap of about 4 from a 2-point feature,
and only where the twin exists.

The labels do make the distinction, since the rollouts are paired. Over the
same pools, at turns the race alone decided, for pairs of survivors 1 to 4
points apart:

| | Same tiles played | Other pairs |
|---|---|---|
| Pairs | 2,510 | 25,070 |
| Per-rollout sd of the paired difference (median) | 0.074 | 0.138 |
| Mean win-probability difference | +0.008 | +0.007 |
| Higher-scoring move's share of the pair's mass, median | 1.00 | 0.92 |
| The same, mean | 0.72 | 0.59 |
| Lower-scoring move holds the larger share | 18% | 36% |

The share rows are over the pairs holding more than 5% of their turn's
mass. "Same tiles" includes the same tiles on other squares, where the
lower-scoring move can be the better one, so part of the 18% is right. The
reading for a model is how it splits these pairs against the labels' 72%.

The arms, in the order they are tried:

1. **Group features as inputs,** computed by the engine for every candidate
   at almost no cost: its score gap to the best-scoring move that keeps the
   same leave, its rank among those, and the same among the moves that
   cover the same squares. They state the dominance outright.
2. **A second stage in which the top `N` compare.** Every candidate is
   scored alone, at a fixed cost each; the best `N` by that score, 16 to
   32, then attend to each other for a few layers and get refined logits.
   That is at most about 1,000 pairs whatever the pool's size.
   - It is the agent's own shape, and the data's: the first stage trains
     on the screen's labels over the whole pool (the `.pool`), the second
     on the turn's labels over the survivors (the `.survivors`), with the
     agent's survivors as the set in training.
   - A turn's labels put their mass on about 20 moves.
   - As Bob's reply the policy scores only his top `K` by equity, so all of
     them compare.
3. **Group summaries,** if near-twins are still unresolved: each candidate
   reads a pooled summary of its group, such as the best first-stage score
   among the moves with its leave, at one pass over the pool.

Full attention among all of a pool's candidates is not an arm: 250,000
pairs a layer at the median pool and 13.8 million at the largest.

**The attention is steered, not restricted.** Within the top `N`, each pair
gets a few exact features added to its attention score: the same leave, the
squares the two share, the same row or column, the score difference. Moves
that keep the same leave share their future draws and differ only on the
board; moves on overlapping squares compete for one spot. Hard groups would
be ragged, one word slid along a row is hundreds of moves, and a mask would
shut out the comparison that matters whenever the dominating move sits in
another group.

## The policy reply

Under `--reply policy`, Bob's reply in a sim is the policy's top move among
static equity's top `K` at his rack, and Alice then replies by HastyBot and
the value network values the end state, as now. Blocking is Bob's decision,
and HastyBot's move is what cashes a setup, so Alice's ply stays mechanical.

- **Only the survivors' sims use it.** The screen keeps the `hasty` reply:
  it covers hundreds of moves, and an unblocked setup looks better under it,
  so the screen errs toward keeping the moves the policy reply then judges.
  The survivors' sims are 10 candidates by up to 1,000 rollouts, each with
  its own rack for Bob: at most 10,000 policy positions a turn, 32,000 late.
- **Bob's belief about Alice's rack** is one rack inference query per
  candidate, since it reads only what her move shows.
- **The inputs are encoded on the device.** PolicyBot spends about a
  millisecond of CPU a decision on them, which 10,000 decisions a turn
  cannot afford. The rollout kernel's cross-check code and the value
  network's device encoder are the parts to build from, and the encoding
  stays the one training uses.
- **The kernel runs in stages:** Bob's top `K` by equity, the policy call,
  his move applied, Alice's reply, the leaf. `K` is read from step 4: the
  smallest at which the policy's top move over the whole pool is almost
  always among equity's top `K`.

The cost is unmeasured. The smallest transformer timed on this GPU, a
board-only trunk of width 64 and 4 layers, ran 62,000 positions a second, at
which a turn's 10,000 are a sixth of a second; the policy is wider and
carries candidate tokens, so step 5 measures it before anything is sized.
