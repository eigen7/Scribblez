# Scribblez documentation

The index of everything under `docs/`. Documents fall into four kinds: the
direction (why and what next), the system as built (how it works today),
results (what a run or experiment measured), and plans (the record of a
decision, in [plans/](plans/README.md)).

## Direction

- **[design.md](design.md)**: the north-star design. Why existing engines are
  beatable (context-blind leave evaluation, naive rack inference), and the
  target architecture: a public belief system, a unified Q/V network, GADDAG
  move generation and Monte Carlo search.
- **[roadmap.md](roadmap.md)**: the implementation plan. The direction
  (DeepBot: a belief-input value network, cheap self-play with searched labels,
  continuous training), its phases' status, what is already built, the two
  models it trains, and the earlier directions.
- **[simulation_information_flow.md](simulation_information_flow.md)**: how
  far one simulation's information travels in the game tree. An idealized
  agent works through the Richards–Johnson exchange, then the vocabulary
  (steering and valuation, local or sideways, at action and chance nodes)
  classifies schemes from Macondo's BestBot, which only averages, to ones
  where information flows sideways and backward. The motivation behind the
  sim-evidence and sim-labeled-candidates plans.
- **[evaluation_plan.md](evaluation_plan.md)**: the measurement half. What past
  measurements established, and the match and evaluation machinery and its
  known gaps. SupremeBot's measurements live in its own build order.

## The system as built

Data and models:

- **[architecture.md](architecture.md)**: how a self-play game becomes a
  training row. The component chain, the `.slog` format, the
  replay-reconstruction invariant, random openings, seeding.
- **[model_architectures.md](model_architectures.md)**: wiring diagrams and
  loss tables for the position evaluation network and the spatial trunk the
  trained networks share.

Training:

- **[generational_training.md](generational_training.md)**: the generate→train
  lifecycle (rows-clock, sliding window, reuse-driven epochs, live controls),
  plus the forward-looking game-pool producer, resource-contention manager and
  distributed-worker design it grows into.
- **[wsd_lr_schedule.md](wsd_lr_schedule.md)**: the trainers' cyclic
  warmup-stable-decay learning-rate schedule. Why cycles rather than a single
  decay or a manual control, the exact shape, the controller's bookkeeping,
  per-trainer sizing, known limitations, and the design-review record.
- **[position_eval_workload.md](position_eval_workload.md)**: the training
  workloads on the master dashboard. The workload-spec contract (roles,
  params, stats, tabs), distributed self-play generation via staging and
  controller-side ingest, and the trainer as a singleton consumer worker.

Dashboard and compute:

- **[master_dashboard.md](master_dashboard.md)**: the React dashboard as the
  single entrypoint for all work. The workload registry, the job-control plane
  (launching and stopping local, ssh and rented workers from the browser), and
  workload-specific analysis tabs.
- **[react_dashboard.md](react_dashboard.md)**: the dashboard's
  implementation. A React shell over a Python data API, embedded Bokeh metric
  figures, and the interactive Positions tab.
- **[cloud_compute.md](cloud_compute.md)**: how work runs on machines
  Scribblez does not own. The dependency-only worker image, per-arch code
  bundles copied into each container, and the ssh collection that brings
  results back to the local mount so analysis runs unchanged.
- **[blind_spots.md](blind_spots.md)**: collecting positions where a play from
  outside HastyBot's top moves out-sims all of them. Running the `blind_spots`
  workload across a fleet, what workers deliver, and turning a tag into a
  committed examples directory.

## Results

- **[endgame_bench_results.md](endgame_bench_results.md)**: the endgame
  solver's measured cost and strength against its node budget. Methodology,
  the seat-mirrored head-to-head protocol, and the shipped default of 400.
  The captured margin-sweep run behind its figures is
  [data/endgame_margin_sweep.txt](data/endgame_margin_sweep.txt).
- **[move_set_eval_results.md](move_set_eval_results.md)**: the v1 (A3) curves.
  How well the distilled candidate filter reproduces the teacher's ranking on
  a full-sweep held-out slice, against the static-equity shortlist, and what
  the numbers do and do not establish. The move set evaluation code has since
  been removed.
- **[move_set_eval_v2_results.md](move_set_eval_v2_results.md)**: the run that
  closed roadmap item 1. The first corpus with per-candidate placement planes
  and the student trained on them, against the v1 curves and the static-equity
  shortlist. Its code has since been removed.
- **[value_net_results.md](value_net_results.md)**: the value
  network's first runs, as SubtreeBot's rollout-leaf model. Transformer
  against conv trunk, with and without the join planes, against the win
  table. The TensorRT throughput sweep behind the model's size, and why the
  conv trunk is the one to serve.
- **[deep_bot_phase0_results.md](deep_bot_phase0_results.md)**: DeepBot's
  search budget, measured: legal moves per turn (blank racks dominate the
  greedy turns' cost), the cutoff value's spread from one deal to the next at
  `k` = 0, 2 and 4 plies, and the value network's throughput against rows a
  call.
- **[deep_bot_action_values_phase0_results.md](deep_bot_action_values_phase0_results.md)**:
  the action-value network's cost model constants. Where self-play's and the
  search's time goes, each network's cost a call against its rows, the CPU's
  cost of a decision (finding cross-check changes dominates), and the bus.
- **[sim_obs_experiment_results.md](sim_obs_experiment_results.md)**: the
  sim-evidence kill-test. Its numbers, controls and verdict (pass). The
  sim-observation code it ran on has since been removed.
- **[film_conditioning_results.md](film_conditioning_results.md)**: the
  `use_film` post-mortem. FiLM makes the leave-to-cross-check binding
  expressible, and the gate engages, but it does not close the gap on the
  motivating test position. Why (a learned frequency prior; a placement
  objective at ~1% of the trunk gradient), with BatchNorm noise ruled out, and
  the two experiments that follow.
- **[pos6-analysis.txt](pos6-analysis.txt)**: a captured sim-evidence probe
  session on test position `pos-6`: per-candidate sim evidence and the
  opponent-reply hot spots. The probe script it came from no longer exists.

## Analyses

- **[analysis/richards-johnson-exchange/](analysis/richards-johnson-exchange/README.md)**:
  Nigel Richards's EELLT exchange from the 2025 World Cup, which no engine
  setting approves of, and why it may nonetheless be the winning play. Board
  images are rendered by the repo's own board renderer; the directory holds
  the game, the variants and the render config.
- **[analysis/hidden_blind_spots.md](analysis/hidden_blind_spots.md)**:
  worked positions from the hidden-leaves blind-spot set, where a move far
  down HastyBot's ranking out-sims its top ten. What each winning move is
  doing (hook setups for a held tile, fishing when far behind, who empties
  the bag, late exchanges), and which verdicts lean on the rollout opponent
  never passing or blocking. The GPU workload that collected the set has since
  been removed.

## Plans and design proposals

Plan-reviewed designs, incident write-ups with their fix plans, and the
proposals behind landed or deferred work. A plan is the record of a decision;
the documents above describe the system as it is.
[plans/README.md](plans/README.md) says more about each, including whether it
has landed.

- **[plans/sim_residual_feedback.md](plans/sim_residual_feedback.md)**: feeding
  rollout evidence back into the value models, and choosing the next candidate
  to sim with a learned expected-gain (proves-best) head.
- **[plans/rack_conditional_evidence.md](plans/rack_conditional_evidence.md)**:
  keeping evidence per sampled opponent rack so knowledge found simming one
  candidate transfers to the rest of the turn.
- **[plans/supreme_bot.md](plans/supreme_bot.md)**: a search whose every
  decision, and the final pick, is made by one network reading every probe
  run so far this turn, with no per-node statistics.
- **[plans/supreme_bot_m1a.md](plans/supreme_bot_m1a.md)**: how M1a, the
  held-out transfer test, gets built: the engine changes, the record format,
  the reader and the evaluation harness.
- **[plans/sim_labeled_candidates.md](plans/sim_labeled_candidates.md)**: the
  teacher's second target stream, sim outcomes over every simmed candidate at
  sampled self-play positions.
- **[plans/generational_teacher.md](plans/generational_teacher.md)**: advancing
  the teacher by promotion, with teacher-bound corpus generations and a
  student trained over a sliding window.
- **[plans/footprint_native_placement.md](plans/footprint_native_placement.md)**:
  making placement footprint-categorical end to end.
- **[plans/pov_calibration_bias.md](plans/pov_calibration_bias.md)**: the
  teacher's measured bias toward the point-of-view player, its diagnosis, and
  the phased fix plan.
- **[plans/fp16_safe_serving.md](plans/fp16_safe_serving.md)**: the FP16
  activation-overflow incidents and their resolution: the value models serve
  BF16; the FP16-served value network holds its activations down in training.
- **[plans/lexical_features_for_value.md](plans/lexical_features_for_value.md)**:
  giving the value models lexical foresight through engineered, GADDAG-computed
  input features instead of network-internal lexical knowledge.
- **[plans/cloud_training.md](plans/cloud_training.md)**: running the trainers
  on rented GPUs, several tags in parallel.
- **[plans/cloud_machines.md](plans/cloud_machines.md)**: rented AWS instances
  as task-scoped ssh machines the dashboard launches, idles and terminates.
- **[plans/gpu_hasty_rollouts.md](plans/gpu_hasty_rollouts.md)**: whether
  batches of HastyBot rollouts can run on the GPU faster than the
  multithreaded CPU engine, and the plan to build it.

## The lexical-NN experiment track

Probe experiments asking whether a network can internalize or query the
lexicon. Their findings (a compiled-lexicon tool helps only when its structure
matches the task's shape, and a plain network cannot spell a word's interior)
are what justify giving the value models engineered lexical features instead
([plans/lexical_features_for_value.md](plans/lexical_features_for_value.md)).

- **[lexical_tools.md](lexical_tools.md)**: the catalog of compiled-lexicon
  modules (DAWG walks, anagram search, KV memory) and the registry interface.
- **[word_validity_experiments.md](word_validity_experiments.md)**: experiment
  1, classifying real words against statistically matched phonies. The ordered
  DAWG walk wins.
- **[rack_best_experiments.md](rack_best_experiments.md)**: experiment 2, the
  best word in an unordered rack. The anagram tool wins where the ordered walk
  fails, and generation is genuinely harder than discrimination.

## Images

[images/](images/) holds the figures the documents embed. The `arch_*.svg`
architecture diagrams are generated by
[py/tools/plot_model_architectures.py](../py/tools/plot_model_architectures.py)
and the `endgame_*.svg` figures by
[py/tools/plot_endgame_bench.py](../py/tools/plot_endgame_bench.py); edit the
scripts, not the SVGs.
