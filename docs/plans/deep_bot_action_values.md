# DeepBot: an action-value network

**Status: proposed 2026-12-08; phase 1 built into the `deep_bot` workload
2026-12-13, its cross-check input 2026-12-14; phase 0's readings taken
2026-12-18 ([deep_bot_action_values_phase0_results.md](../deep_bot_action_values_phase0_results.md)).**
This adds a network to [deep_bot.md](deep_bot.md)'s DeepBot that values
every legal move of a position in one call. Phase 0's two profiler readings
wait for the container to be allowed the GPU's performance counters and
`perf_event`. What each phase measures shapes the next one. No pass or kill
thresholds are fixed in advance.

**Decision.**

- **An action-value network** reads the position before a move, with the
  mover's whole rack, and gives a value for each legal move. It is trained to
  reproduce the value network's value of each move's afterstate: a student
  of the value network, not a network trained on game outcomes (Labels,
  below). It trains generationally in the `deep_bot` workload, beside the
  value network it learns from.
- **The aim is speed.** A decision costs one trunk row plus a cheap head
  row per legal move, in place of the 10 to 50 full value network rows it
  costs today. Finding moves static equity ranks low is not counted on.
- **Where it runs is decided by measurement:** a cost model over a few
  measured constants picks among three layouts, from move generation on the
  CPU to search lines that stay on the GPU between plies.
- **The head's form is settled first,** by the workload's readings. A head
  that scores each move from a sum of per-square embeddings can be fused
  into the GPU move generator; a head that reads each move as a token
  cannot. Which of the two ranks moves well enough decides which layouts are
  open.

## Why

**The value network is most of the cost of both self-play and the search.**

- **Self-play** ([deep_bot_cheap_self_play.md](deep_bot_cheap_self_play.md),
  phase 1): 156 games a second valuing static equity's top 10, 73 at the
  default 50, and 40 at 100. That is about 4.3 ms a game plus 0.2 ms a game
  per candidate, the value network's ~100K evaluations a second over about
  20 decisions a game. At 50 candidates the value network is about three
  quarters of the time, and about 5 of 28 cores are busy.
- **The search** costs 2 × `ply_moves` + 1 value network calls a line, 101 at
  the default 50 and about 1.25 ms a line. It is bound by the GPU, with about
  4 of 28 cores busy. Its pick gains about 0.0005 of win probability a
  decision for each doubling of deals, still climbing at 256
  ([deep_bot_search_selection.md](deep_bot_search_selection.md)).

**Rows, not calls.** Today's rows are already batched: a decision's
afterstates join other decisions' in calls of up to 1,024 rows, the
search's a ply at a time and self-play's gathered across games. So a
decision's cost is its rows' cost. An action-value network costs a decision
one trunk row, about a value network row if the trunks match, plus one head
row per legal move, about 600 at the known positions and thousands with a
blank. Its moves batch as today's rows do: the pack's trunk rows in one
call, with all their moves on one axis that indexes each move's position.

| | Value network rows today | With action values | The rest |
|---|---|---|---|
| A self-play game, 50 candidates | ~1,000 (~10 ms) | ~20 trunk rows, ~12,000 head rows | ~4.3 ms, not yet broken down |
| A 2-ply search line, `ply_moves` 50 | 101 (~1.25 ms) | 3 trunk rows, ~1,200 head rows | 2 move generations |
| The same, `ply_moves` 10 | 21 | 3 trunk rows, ~1,200 head rows | 2 move generations |

**It pays only if a head row costs far less than a trunk row.** Against 50
value network rows, 600 head rows break even at about a twelfth of a trunk
row each; against `ply_moves` 10, at about a sixtieth. A token head's row is
one query attending over the trunk's 225 square tokens, against several
transformer layers over all 225 for a trunk row, so it should cost well
under a hundredth of one; a factored head's row, a sum of a few embeddings
and a small network, less still. If head rows are near free, self-play could
run about three times as fast before its other 4.3 ms binds, and a search
line 7 to 30 times as fast before its move generation binds. The head's
cost is measured in phases 0 and 1, and what the other costs are is phase
0's first question.

**Recall is not the reason.** At 2.0% of self-play's prefilter tests the
value network's best was outside static equity's top 50, and the mean
shortfall was 0.00057 of win probability, most of it from three turns. In
the search's lines, 10 moves a ply pick as well as 50 through 128 deals. The
action-value network is not expected to find much that static equity's top
50 misses, and its value does not depend on it.

**Why not before.** [deep_bot.md](deep_bot.md) ruled out a network as a
prefilter stump because a stump runs on every legal move. That holds for a
network evaluated per move. This one runs its trunk once per position, and
only its head runs per move. The policy networks of the retired policy_set
workload ran into problems this design avoids:

- **Near-top ranking.** Its gain-predicting form, trained by mean squared
  error over all candidates, never learned to rank moves within a few equity
  points of the best: those were about 0.25% of the candidates, too few to
  pay for a feature. Here the loss is ranked within each position (below).
- **Labels.** Its labels were hasty rollouts over a few candidates a
  position, noisy and costly, and it generalized poorly until about 6,800
  positions. Here every
  legal move of a labeled position gets an exact label from the value
  network.
- **Throughput.** PolicyBot was bound by policy calls made one at a time,
  and its CPU cross-check deltas cost 2.5 ms a decision until they moved to a
  GPU kernel. Both are engineering, and phase 0 measures them up front.

## The network

**Input:** the position before the move, from the mover's side, as the
value network encodes a position (`ValueNetInputEncoder`): the board,
cross-checks, the mover's rack in place of a leave, the belief over the
opponent's leave, the scores and the bag.

**Output:** for each legal move, the value network's value of its afterstate.
The value network values a move's afterstate before either refill, so a
move's label is one value network row, exactly what DeepBot's greedy
evaluates today.

**A move as the head reads it:** each placed tile's square and letter (a
blank's letter apart from the same natural letter's), the tiles it uses from
the rack, so the leave is the rack less them, its score, and its leave's
static value. The last two are what static equity is made of, and the move
generator has them for free. Also the cross-checks it changes (The
cross-check gap, below).

**Two head forms:**

- **Factored head.** From each square's trunk token the head makes two
  vectors, `u` and `w`, and a tile of letter `l` on square `q` contributes
  `u(q) * a(l) + w(q) + b(l)`, with `a` and `b` learned per letter. A move's
  vector is the sum of its tiles' contributions plus a projection of its
  leave's counts, its score, its leave's value and the trunk's pooled
  vector, and a small network of that vector is its value. The move
  generator can evaluate it as it enumerates moves, from a table of `u` and
  `w` per square that the trunk's call leaves on the device, and keep only
  the best few, as the GPU rollout kernel does with static equity. No move
  list is needed, and the move count does not matter. Whether a sum of
  per-square terms sees enough of a move's interactions is the open
  question.
- **Token head.** The same move vector starts a token that attends to the
  trunk's tokens (the squares', the tile registers' and the global one) for a
  layer or two before the small network. It sees what a sum cannot: the
  hooks a move makes and the lanes it opens, as the board around its squares
  shows them. It needs every legal move listed and encoded, thousands for a
  rack with a blank, so it cannot run inside the move generator.

The factored head is the token head with no attention layers, so the two
differ in one setting.

**Loss: ranked within each position.** A softmax over the position's moves
against the teacher's values at a temperature, so that the moves near the
top carry the loss, plus a squared-error term on the values for the moves
near the top. Mean squared error over all moves would repeat the policy_set
failure. A small squared-error term over every move keeps the values on the
teacher's scale, which the search needs: its lines end in a move's value.

**A separate network first.** A per-move head on the value network's own
trunk would share features and one export, but it ties the two networks'
training together. That is worth trying once a separate network works.

## The cross-check gap

The network sees everything the value network sees of a move's afterstate,
or can derive it from the position and the move, except the afterstate's
cross-checks: working them out takes the lexicon. The value network's input
holds them as planes, one bit per letter, axis and square, with nothing
derived from the belief.

**Where a move changes them.** A horizontal play of K tiles on row r
changes cross-checks on at most 2K + 2 squares, each on one axis only:

- the squares just above and below each placed tile's column segment (the
  tiles above it, the tile, the tiles below), on the vertical axis. These
  depend on the square and the letter alone, not on the rest of the move,
  so a position can work each out once and share it among every move that
  puts that letter there.
- the squares just before and after the main word, on the horizontal axis,
  which depend on the whole word.

A vertical play is the same with rows and columns swapped. The squares the
move fills become occupied, which the move already says.

**The check** (`crosscheck_gap_tool`, `py/scripts/action_value/crosscheck_gap.py`):
the value network valued every move a prefilter test values twice, once with
its own planes and once with the position's pre-move planes cleared on the
squares the move fills, which is all the network knows of them. On 200
turns of mse-net-1's games (generation 420, its value network of that
generation, 131,725 moves, about 660 a turn):

- No move changed more than 2K + 2 squares, and none changed a square on
  both axes.
- With the stale planes, the value network's best agrees with its own best
  in 75% of turns, and its pick gives up 0.0036 of value on average (p90
  0.014, 12% of turns over 0.01). Static equity's best agrees in 64% and
  gives up 0.0072 (p90 0.023, 19% over 0.01). The stale planes cost half
  what ranking by static equity does.
- The largest changes are moves that open a comeback for the opponent: in
  one turn with most moves near 0.93, a handful of cheap plays fall to about
  0.2 with their own planes and stay near 0.93 with stale ones.

The check reads one way only. A small change would have said the network
needs no cross-check input; a large one may partly be the value network
reading planes inconsistent with the board, which it never trained on. It
says the gap may be worth closing, not by how much.

**The input** (built 2026-12-14, before phase 1's readings: closing a gap
the check shows costs half of static equity's shortfall was judged worth
it without a finer measure). Each move carries up to 16 changed squares
(`CrossCheckChangeFinder`, encoding/cross_check_changes.h), each its cell
(passed in, not left to the network to find), its axis, and its masks
before and after the move. A mask travels as three 9-bit chunks, one float
each, which the network unpacks with floor arithmetic; every chunk is an
integer FP16 holds exactly, so no kernel is needed to unpack them and a
square is 8 floats. In the head, each square's trunk features and its masks
and axis meet in a vector of 16 through a GELU; the squares' sum is
projected to the head's width and added to the move's vector. It is a sum
over squares, as the factored head's tiles are, so both head forms read it.

Its costs:

- **Finding the changes on the CPU:** 3.6 µs a move on one thread, by
  placing the move with Board's incremental cache update and taking it back:
  about 1.8 ms for a decision of 500 moves. That is fine for training rows,
  not for serving. PolicyBot's GPU cross-check delta kernel (commit
  2a8bef5f, retired with PolicyBot; its device helpers live on in
  `cross_check_device.cuh`) found the same changes for every candidate in
  one launch, and is phase 2's way to them.
- **The head under TensorRT** (FP16, mse-net-1's trunk, the GPU shared with
  a live tag): 0.10 to 0.15 µs a move with no to two attention layers,
  against 0.03 to 0.05 µs without the input, so a position of 500 moves in
  about 60 to 90 µs.
- **Training:** at 256 positions of 1,024 moves in bfloat16, the head's
  peak memory goes from 3.0 GiB to 4.8 GiB and a step from 85 to 164 ms
  (factored head) or from 97 to 186 ms (one attention layer).

## Labels

**A student, not a network trained on outcomes.** A move's action value is
the value of its afterstate, which the value network already estimates, and
a network trained on game outcomes directly would get one label a position,
for the move played:

- **That label is mostly noise.** A win or loss has a standard deviation of
  about 0.5; the moves the head must order differ by 0.001 to 0.01.
- **It cannot be ranked.** A loss that orders a position's moves needs more
  than one of them labeled.
- **It sees only the moves self-play plays,** mostly its best, so the head
  rarely meets the moves it must rank below them.

The value network learns from the same one-label-a-position data, but it
reads each candidate's afterstate whole, through its trunk, so it can rank
moves it never saw played. A thin head must learn what a move does to the
position, and the cheapest teacher of that is every legal move of a position
labeled. Distillation gives that: about 600 labels a position, exact
relative to the teacher. The value network stays the one network trained on
outcomes, unchanged, and the student cannot beat it: it is a device for
speed. One network with both heads, its afterstate head teaching its
per-move head, would be a single model and export; it is an ablation once
two networks work (Open questions).

**From the release that played the games.** Self-play's prefilter test
already values every legal move on a random share of turns (4.8% by
default, about one turn a game). The labels are those values: the test
turn hands them to the game with its record, and the .slog writer files
them. A generation's labels come from the value network that played its
games, at most a training window behind the student.

- **What the test skips, the labels skip.** The test leaves unvalued a play
  of a blank 40 or more points below the turn's best score (the blank rule),
  about a third of all legal moves, and never tests a rack with both blanks.
  Serving the network applies the same rule, so it never ranks a move it
  never learned. Valuing those moves too would cost about 1.6 times a test
  turn's value network rows: by mse-net-1's move counts, roughly a quarter
  more of self-play's value network work.
- **Only turns that have a belief.** The writer keeps the turns the chunk's
  `.belief` sidecar covers, the rack inference rows' region: not a random
  opening's plies before its last, and not the turns after the bag empties.

- **Labels are stored, inputs rebuilt by replay**, as
  [../architecture.md](../architecture.md) requires: an `.actionvalues`
  sidecar beside each .slog keeps each labeled turn's legal moves and their
  values, and the data loader's action-value task replays the game to the
  turn and writes the position before the move with up to a fixed number of
  its moves. Past that number, a turn's row keeps the best half by value
  and draws the rest from the others.
- **Label and input share one belief.** The teacher values the moves in
  belief mode under the release's rack inference model, which the chunk's
  `.belief` sidecar records for the turn, within its stored precision, and
  which the row's input reads.
- **The trainer needs each move's encoding**, built by the same function the
  engine uses at inference, through the FFI. Duplicating it in Python would
  let the two drift.
- **The test's share sets the data rate.** At one test a game, self-play ran
  47 games a second against 73. The share can rise with the speedup.

**Generational from the start.** The network is the `deep_bot` trainer's
fourth model, after the draw network. A new one starts from the value
network's trunk with the tag's head (`action_head_layers`; 0 the factored
head). Each generation it trains one epoch over its window's labeled turns,
is read on the generation's held-out sample before training, and is exported
into the release, which does not yet serve it. A window without labels, such
as a tag's generations from before the labels, trains nothing, so no
generation needs relabeling. A separate offline pipeline would train
against a teacher that a running tag has already left behind.

## Where it runs

Throughput is the least of three rates: the CPU's (per decision, times
threads), the GPU's (trunk, head and any kernels) and the bus's (bytes per
decision). A layout that overlaps the CPU and the GPU gets the least of
them. One that alternates gets their harmonic sum, as the search's
`play_ply` does today: prepare every line on the CPU, then one value
network call, then finish every line.

| | Move generation | Crosses the bus per position | Likely bound |
|---|---|---|---|
| **A** | CPU, which also encodes the position and every move | the encoded inputs: 83 planes of 225 floats, about 75 KB, plus the moves | the CPU's encoding and the bus |
| **B** | CPU, which sends the compact position and a compact move list; the device encodes | a few hundred bytes plus about 10 a move | the CPU's move generation |
| **C** | GPU, scoring each move with the factored head; lines apply moves and draw on the device | nothing between plies | the GPU |

- **The search's value network already runs as B:**
  `GpuRolloutValues::predict_wld` sends compact leaves and encodes them on the
  device (`encode_host_leaves`). Its calls are serialized and do not overlap
  the CPU's work.
- **B for the search.** With the GPU's work cut 7 to 30 times, the CPU's
  two move generations a line become comparable to it. Overlapping them, by
  splitting the lines into two groups that take turns on the CPU and the
  GPU, may matter as much as the layout.
- **C for self-play past B.** Self-play's move generation stays on the CPU in
  B. The GPU rollout kernel played HastyBot rollouts at 3.7 to 7.5 times
  the 28-thread CPU's rate, the most on racks with blanks
  ([gpu_hasty_rollouts.md](gpu_hasty_rollouts.md)). C needs the factored
  head.

## Phases

0. **Measure** (after Match 1). Each reading is a constant of the cost model.
   All but the CPU sampling and the stub head were taken 2026-12-18
   ([deep_bot_action_values_phase0_results.md](../deep_bot_action_values_phase0_results.md)).
   - **Profile today's self-play and search** with Nsight Systems: per CPU
     thread and GPU stream, the time in move generation, encoding, copies,
     value network and rack inference calls, endgame solving and waiting.
     The aim is self-play's 4.3 ms a game not spent on the value network, and
     the search's idle cores.
   - **The trunk's cost against batch size,** 1 to 4,096 rows: through
     DeepBot's route with `search_budget_tool --measure throughput`, and for
     the network alone with `trtexec` on the value network's export. The
     readings are the fixed cost a call and the cost a row.
   - **Today's pack sizes:** the rows of each call self-play's batcher makes
     across games, and the gaps between calls. Small packs or long gaps would
     be a cost of their own, whatever the network.
   - **The CPU's cost a decision:** generating every legal move (not
     HastyBot's best-first search), encoding the position, and encoding
     every move token, on one thread and scaled to 28.
   - **The bus:** bytes a position under A and B, and pinned host-to-device
     bandwidth with copies overlapping compute.
   - **A factored head in the GPU move generator:** a stub head (embedding
     loads and a small network) in place of static equity in the rollout
     kernel, measured with Nsight Compute against the kernel as it is.

   **Prerequisite:** Nsight Compute, and Nsight Systems' CPU sampling, need
   the GPU's performance counters and `perf_event` open to the container. The
   image or the host must allow them before phase 0.
1. **The network in the `deep_bot` workload,** in tags seeded from
   `deep_bot/mse-net-1`:
   - token head against factored head (`action_head_layers`);
   - the loss's temperature and near-top term;
   - how many labeled turns it needs, which the prefilter test's share sets.

   The readings, each generation on the trainer's held-out sample, are
   agreement with the value network's best, and the shortfall of the
   network's best and of its top 3, 5 and 10 against the value network's
   best, beside static equity's, for racks with and without a blank.
   Shortfall weighs a miss by its cost, which agreement alone overstates.
   `py/scripts/action_value/trt_timing.py` times a network in TensorRT,
   trunk and head together at today's move counts, for the cost of a head
   row against a trunk row. At mse-net-1's trunk (width 64, depth 4) in
   FP16, a value network row cost 9 to 14 µs, the network's trunk 8 to 20 µs
   a position, and a head row 0.03 to 0.05 µs a move, with no to two
   attention layers: a position of 500 moves in about 30 µs against 5 ms.
   With the cross-check input, a head row costs 0.10 to 0.15 µs (The
   cross-check gap).
2. **The layout,** from phase 0's constants and phase 1's head form.
3. **The search on action values:** each ply's mover plays the network's
   best. The readings are lines a second, and the pick's gain on the 200
   turns of phase A, scored on the deals of the 512-deal run as the
   `ply_moves` sweep was.
4. **Self-play on action values:** the network picks the top few and the
   value network chooses among them. The readings are games a second and the
   shortfall against the prefilter test's every-move values.

## Open questions

- **How many of the network's best the value network checks** in self-play:
  a few checks cap the cost of the network's misses at a small price.
- **One trunk or two:** a head on the value network's trunk (above).
- **Exploration:** whether exploratory plies draw from the network's values
  rather than the value network's.
- **The search's root:** the network's top 25 in place of static equity's,
  at no cost once it exists.
