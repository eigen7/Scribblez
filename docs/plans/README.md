# Plans and design proposals

Each document here records a decision: the problem, the design chosen, the
alternatives it beat, and how it lands. Each opens with its status. The
system-as-built documents indexed in [../README.md](../README.md) describe
what exists; a plan says why it was built that way. A plan whose work has
landed keeps its rationale and review record even where the code has since
moved on. New plans go here, not in `docs/` proper.

## Modeling and training

- **[sim_residual_feedback.md](sim_residual_feedback.md)**: *built; on
  hiatus before training, superseded by supreme_bot.md.* Feeding Monte Carlo rollout evidence back into the value
  models, re-evaluating the move set conditioned on it, and choosing the next
  candidate to sim with a learned expected-gain ("proves-best") head. The
  kill-test passed; the fusion stage, the move proposal model and the
  sequential agent (UltimateBot) exist. The gen-1 frozen-backbone trial is
  the recorded floor.
- **[rack_conditional_evidence.md](rack_conditional_evidence.md)**:
  *proposed, plan-reviewed, not built; on hiatus, superseded by
  supreme_bot.md.* Extends the sim-residual loop so that
  what the sims of one candidate find transfers to the rest of the turn:
  evidence kept per rack index, an evidence-conditioned reply policy inside
  rollouts, outdated rollouts re-priced or re-run rather than discarded, and
  one acquisition rule over (candidate, rack indices). Built one layer at a
  time against an expert-labeled evaluation set.
- **[supreme_bot.md](supreme_bot.md)**: *plan-reviewed, not built;
  superseded by deep_bot.md.* The unconstrained form of the same goal: every step of every probe
  becomes a token in one context, and a causal transformer reads it to choose
  the moves and draws inside probes and the final pick. No per-node statistics
  or backup rule. Tokens describe content, not tree position, so any probe can
  inform any decision. Built as a learned reader over fixed probes first
  (gated against shrinkage on face-up leaves, then repeated in standard
  Scrabble), then learned move choices, then learned draws.
- **[subtree_bot.md](subtree_bot.md)**: *proposed, partly built.* A two-level
  simulation agent for standard Scrabble. For each candidate and each sampled
  opponent rack, the opponent's reply is chosen in a subtree run on the
  opponent's own beliefs. Sims are two mechanical moves ending at a value
  network, with racks from a generational rack inference model. Each sim's
  residuals against a search network (value, per-square ownership and
  points, end-of-game outcomes, and the opponent's searched reply) are
  stored for the turn and read back by the same network, which steers which
  moves get sims, across racks and candidates, chooses the opponent's reply,
  and budgets the opponent's subtrees.
- **[subtree_bot_v0.md](subtree_bot_v0.md)**: *proposed, not built.* The
  implementation plan for SubtreeBot's first two models, trained from
  HastyBot-vs-HastyBot games in standard Scrabble. First, a standalone rack
  inference model, with free labels from replay, a 5-move history with
  pre-move cross-checks, and a 29-float output (a weight per letter plus a
  tilt on absolute leave value) over the exact pool prior, trained by a
  streaming pass over a leave table the engine builds in memory. Then the
  policy-set model in both forms, on exhaustively simmed pools whose rollouts stop at a
  win table, with opponent leaves drawn from the rack inference model. Each
  is one dashboard workload that generates, trains, slides its window and
  publishes eval metrics. The win table is a standalone fit that the rack
  inference workload also refits each generation, and every artifact carries
  a format version distinct from its generation.
- **[subtree_bot_roadmap.md](subtree_bot_roadmap.md)**: *proposed, not built.*
  The order of SubtreeBot's remaining work. The agent whose sims use HastyBot's
  replies is matured first: an exact last turn, its parts measured one at a
  time against Macondo's BestBot's, and generations. Then the policy, as a
  transformer, becomes the opponent's reply inside the sims, so that the
  sims' opponent blocks a setup. The opponent's subtree, the evidence store
  and the learned budget wait.
- **[subtree_bot_generations.md](subtree_bot_generations.md)**: *proposed, not
  built.* One workload whose tag is a line of SubtreeBot generations. GPU
  generators play SubtreeBot against itself on the tag's newest models, and
  self-play's own root screen supplies the policy's pools. One trainer
  trains the rack inference model, the value network and the policy on each
  generation, scoring them on it first, and publishes the three as a release
  that running generators pick up. A measure role plays each release against
  fixed opponents and at the known positions.
- **[gpu_hasty_rollouts.md](gpu_hasty_rollouts.md)**: *feasibility analysis
  and build plan, not built.* Running batches of HastyBot rollouts on the
  GPU: a block per rollout, exhaustive word-map probing reduced to an argmax
  (no move lists, no best-first search), L2-resident lexicon tables, and the
  cross-check updates on the device. Measured CPU baseline, a throughput
  model with its break-even point, and a go/no-go microbenchmark as the
  second PR.
- **[supreme_bot_m1a.md](supreme_bot_m1a.md)**: *proposed, not built.*
  The build plan for M1a, SupremeBot's held-out transfer test: probe traces
  in the sim runner, a generator workload writing labels and a new `.sprobe`
  probe sidecar, the reader with the face-up teacher as its prior, and the
  evaluation harness. A noise and saturation measurement sets the corpus size
  first.
- **[sim_labeled_candidates.md](sim_labeled_candidates.md)**: *proposed;
  the measurement (PR 0) landed.* A second target stream for the teacher: sim
  outcomes over every simmed candidate at sampled self-play positions, stored
  in the `.slog`, with soft targets and sibling subsampling. Motivated by the
  ACETA setup-play blind spot in `positions/NWL23/interesting-positions/`;
  records the survey of how often plays outside HastyBot's top 10 win.
- **[footprint_native_placement.md](footprint_native_placement.md)**:
  *landed.* Placement made footprint-categorical end to end, with the
  per-cell collapse kept only for visualization: the (15,15,13) spatial
  reshape, per-format storage decisions, the PR slicing and its deviations,
  and the plan-review dissent it resolved.
- **[generational_teacher.md](generational_teacher.md)**: *proposed,
  deferred.* The move-set student tracking an improving teacher: the teacher
  as versioned per-tag state advanced by promotion, teacher-bound corpus
  generations on a pair-aware ingest protocol, and the student training over
  a sliding window.
- **[pov_calibration_bias.md](pov_calibration_bias.md)**: *diagnosis
  settled, fix not built.* The teacher's POV calibration bias (about +0.8%
  win probability / +2.5 points toward the POV player): the evidence chain,
  its decomposition into unpinned drift over a stable, slightly negative
  structure, the candidate fixes and gates, and reproduction recipes.
- **[fp16_safe_serving.md](fp16_safe_serving.md)**: *landed.* The FP16
  activation-overflow incident, resolved by serving BF16: the measured
  monotone activation growth, the BF16/FP16/FP32 comparison, and why the
  model-side containment program was removed.
- **[lexical_features_for_value.md](lexical_features_for_value.md)**:
  *partly built, not adopted.* Lexical foresight for the value models through
  engineered GADDAG-computed input features instead of lexicon knowledge
  inside the network. The contingent-draw potential map was built and
  deleted; the post-move cross-check delta has an encoder and a diagnostic
  but is not yet a model input.
- **[deep_bot.md](deep_bot.md)**: *phases 0-6 built.* DeepBot trained
  AlphaZero-style. The value network takes the opponent's leave as a belief
  or a concrete leave, with half its rows hiding the leave. Self-play plays
  the value network's greedy move at most turns and searches a random
  fraction of them. Each search plays every candidate a few greedy plies over
  paired opponent racks, stops at the value network's estimate, races, and
  labels every candidate it valued. Generators follow the newest release. The
  Positions tab compares the value network with that same search at the known
  positions. Its self-play's labeled turns are superseded by
  deep_bot_cheap_self_play.md.
- **[deep_bot_cheap_self_play.md](deep_bot_cheap_self_play.md)**: *the
  project's direction; proposed, not built.* Revises deep_bot.md's self-play
  to make games cheap: normal turns value static equity's top 50, no search,
  a few exploratory plies drawn with a temperature before the first training
  row, and game-result targets. The prefilter dataset comes from an
  observation-only test on a random share of turns, with missed games kept as
  their own `.slog`. A follow-up corrects game results for the luck of the
  draw.
- **[deep_bot_action_values.md](deep_bot_action_values.md)**: *proposed,
  not built.* A network that values every legal move of a position in one
  call, trained on the value network's values of each move's afterstate: one
  trunk row and a cheap head row per move in place of the 10 to 50 value
  network rows a decision costs in self-play and in the search's lines. Phase 0 measures where the time goes and what each
  of three CPU/GPU layouts would cost; phase 1 settles offline whether a
  factored head, which the GPU move generator can evaluate, ranks moves well
  enough.
- **[deep_bot_luck_correction.md](deep_bot_luck_correction.md)**: *proposed,
  not built.* AIVAT-style variance reduction of the value network's
  game-result targets. The generator rates each draw against draws sampled
  from the true bag and files the difference in a `.luck` sidecar. The value
  network trains on the result minus the luck of the draws its row could not
  see, with a mean-squared-error value loss. A baseline, the win table over the
  rack's leave value, comes first; a draw network, a trunk per refill and a
  head per draw, has to beat it on the corrected targets' variance.
- **[deep_bot_search_selection.md](deep_bot_search_selection.md)**:
  *phase A, B1 and Match 1 read; the posterior pick landed (#591).* Why `--search`
  loses to greedy (it plays the best raw mean of 30-odd noisy candidates),
  and the fix: pick by a posterior that counts greedy's value as
  `n0 = σ²/τ²` deals, search about 25 candidates, and search one ply: in
  matches the posterior search beats greedy by about 0.02 at any depth or
  budget tried, so the cheapest wins. By its own values the search gains about 0.0005 a decision
  per doubling of deals, still climbing at 256; ten moves a ply pick as well
  as 50 at a fifth of the value-network calls. Correcting each line for its
  draws' luck removes up to half of a deal's noise but none that the pick
  turns on, so the search does not correct.

## Cloud compute

- **[deep_bot_belief_value_net.md](deep_bot_belief_value_net.md)**: *proposed,
  plan-reviewed, not built.* DeepBot's phase 2 in four PRs: a `.belief`
  sidecar written by the trainer under the pinned rack model, input format
  version 3 in both encoders (the GPU path that serves the value network
  stays, the join planes go), belief mode with a held-out read against
  DeepBot's 16-draw average, and the generation-0 run.
- **[cloud_training.md](cloud_training.md)**: *landed, partly superseded.*
  Running trainers on rented GPUs, several tags in parallel: the trainer's
  record/controls contract, the torch runtime and the bucket legs (all still
  in use), and a Runpod train slot, since replaced by cloud_machines.md.
- **[tag_queue.md](tag_queue.md)**: *landed (#276-#280, live-run fixes
  #281-#291).* A pool that owns its
  machines (laptops, and instances it rents up to a cap) and a global FIFO
  tag queue. Tags lease machines, slots come from the workload's layout,
  eligibility is checked against kinds and summed GPU memory, and release
  drains before it removes. End conditions become uniform (-1 = run forever)
  and optional.
- **[dashboard_state_model.md](dashboard_state_model.md)**: *plan-reviewed,
  revised, not built.* What the queue's first live run taught: normalized
  control records in one SQLite database, with constraints, and the tag state
  the operator sees as a projection of them; one writer with snapshot reads;
  an outbox of operations recorded before every action on the world; the pool
  owning every machine; a recorded home for each tag's training state, moved
  automatically by placement; and a simulation over a fake world that checks
  the invariants through random events and restarts.
- **[cloud_machines.md](cloud_machines.md)**: *landed.* AWS instances as
  task-scoped ssh machines that the dashboard launches, idles and terminates;
  the trainer on the ssh kind; spot; Runpod's removal. The provider lives in
  `py/cloud/providers/`.
