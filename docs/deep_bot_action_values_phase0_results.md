# DeepBot action values, phase 0: the cost model's constants

**Measured 2026-12-18** for phase 0 of
[plans/deep_bot_action_values.md](plans/deep_bot_action_values.md#phases):
where self-play's and the search's time goes today, what a network call
costs against its rows, the CPU's cost of an action-value decision, and the
bus. Two readings wait for the container to be allowed the GPU's performance
counters and `perf_event` (Not yet measured, below).

## Setup

- **Machine:** an RTX 5000 Ada laptop GPU on a PCIe 4.0 link running at x8,
  and an i7-13850HX (8 performance cores with two threads each, 12
  efficiency cores: 28 threads). Nothing else ran on the GPU.
- **Models:** `deep_bot/mse-net-1`'s release 421: the value network (the
  width-64, depth-4 transformer), rack inference and the draw network.
- **Self-play:** the `deep_bot` generator's own `play_game` command for
  mse-net-1: belief mode, 50 candidates, 16 opponent leaves, prefilter tests
  on 4.8% of turns, 64 luck samples, 28 threads.
- **The search:** `search_budget_tool --measure search` at one turn of each
  of 50 games of mse-net-1's generation 420, with its defaults: 2 plies, 50
  moves a ply, 4 to 16 deals.
- **Tools:**
  - Nsight Systems traces of CUDA activity only. Its CPU sampling needs
    `perf_event`.
  - `py/scripts/action_value/phase0_readings.py`:
    - `trace` reads an exported trace's network calls;
    - `trtexec` times a network alone against rows a call;
    - `bus` measures copy bandwidth.
  - `search_budget_tool --measure throughput` times the value network
    through DeepBot's route, and `--measure decision` times the CPU's stages
    of an action-value decision.

## Self-play

At 1,000 games, self-play plays **55 games a second, 18.1 ms a game**, with
about 4.5 of 28 threads busy. A trace of 400 games splits the GPU's time by
network:

| Network | Calls a game | Rows a call (median, mean) | Kernel time a game |
|---|---|---|---|
| Value network | 8.1 | 256, 214 | 12.4 ms |
| Rack inference | 5.9 | 1, 3.0 | 5.0 ms |
| Draw network (luck) | 6.4 | 1, 3.5 | 2.2 ms |

- **The value network is about 14 of the game's 18 ms.** With it replaced
  by a CPU stand-in (`--value-model=synthetic`), self-play plays **250 games
  a second (4.0 ms a game)**, and 278 without luck samples as well.
  - Those 4 ms are what the plan's "other 4.3 ms" was: self-play cannot pass
    about 250 games a second by making the value network cheaper alone.
  - In them the GPU is busy 61% of the time, 2.1 ms a game on rack
    inference and 1.2 ms on the draw network, and about 14 threads are
    busy.
- **The value network's calls are full:** 256 rows, DeepBot's `value_rows`.
  Its kernels run 7.2 µs a row. The gaps between calls are 340 µs at the
  median, and the GPU is busy on some stream 80% of the time.
- **Rack inference and the draw network are called a row at a time.**
  - Their calls are not batched across games: the median call is 1 row.
  - Alone, a 1-row call costs 175 µs of GPU time for either network (Calls
    against rows, below). In the trace, beside the value network's kernels,
    it took 830 µs and 330 µs.
  - Batched, rack inference's 17.5 rows a game would cost about 0.6 ms
    rather than 5.
- **Kernel times in a trace include contention.** Kernels on different
  streams share the GPU, so a network's kernel time in the trace overstates
  its cost alone. The stand-in run is the cleaner measure of what the value
  network costs a game.

## The search

The search took 0.27 s a turn at about 21,600 value network evaluations a
turn: 12.5 µs of wall time an evaluation, and 1.26 ms a line of 101. About
3.5 threads were busy. Tracing slowed it by about a tenth.

- **The value network's calls are full:** 241 rows on average, 256 at the
  median. Its kernels run 6.2 µs a row, and the gaps between calls are
  150 µs at the median.
- **The GPU is busy about half the time** (9.4 of 17.8 s): the search
  alternates between preparing every line on the CPU and one network call.
- **Rack inference took 2.1 s of the 17.8,** at 8 rows a call on average.

## Calls against rows

**Through DeepBot's route** (`--measure throughput`), the value network
costs about **230 µs a call plus 8 µs a row up to 256 rows**. The route
sends host leaves, encodes them on the device and runs the network, one call
at a time. Each size here is its own plan, built for at most that many rows:

| Rows a call | 2 | 8 | 32 | 64 | 128 | 256 | 512 | 1,024 | 4,096 |
|---|---|---|---|---|---|---|---|---|---|
| µs a call | 239 | 271 | 428 | 635 | 1,085 | 2,201 | 5,679 | 16,529 | 69,916 |
| µs a row | 120 | 34 | 13.4 | 9.9 | 8.5 | 8.6 | 11.1 | 16.1 | 17.1 |

**Alone** (trtexec, GPU compute time, one FP16 plan for 1 to 4,096 rows
tuned at 1,024), the value network costs **180 µs a call plus 8.6 µs a row**
up to 256 rows. Past 256 rows it costs more a row, 13 µs at 1,024 and 14 at
4,096, as [deep_bot_phase0_results.md](deep_bot_phase0_results.md) found. So
the route adds about 50 µs a call. Rack inference and the draw network,
alone:

| Rows a call | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| Value network, µs a call | 181 | 186 | 228 | 619 | 2,286 |
| Rack inference, µs a call | 175 | 207 | 604 | 2,132 | 8,574 |
| Draw network, µs a call | 179 | 189 | 215 | 495 | 1,991 |

- **Every network has a fixed cost of about 180 µs a call,** the cost of 20
  value network rows. That is the price of a trunk call made for one
  position. An action-value network's trunk calls batch across positions, as
  today's value calls do.
- **Rack inference costs 33 µs a row batched,** four times a value network
  row.
- A 1-row plan for the route fails to build: TensorRT reports the ONNX
  export's batch axis as static against the engine's dynamic one. No caller
  serves one.

## The CPU's cost of a decision

`--measure decision` timed each CPU stage of an action-value decision on one
thread, at one turn of each of 300 games. Each stage is the least of three
timings. The turns had 1,250 legal moves on average (median 524), and a move
changed 7.1 cross-check squares on average.

| Stage | µs a move | µs a decision, median | Mean |
|---|---|---|---|
| Generating every legal play and exchange | 0.16 | 84 | 195 |
| The position's row (the value network's input) | | 7 | 7 |
| Every move's row | 2.76 | 1,158 | 3,455 |
| of which finding the cross-check changes | 2.67 | 1,120 | 3,343 |
| Today's host leaf per move (`make_rollout_start`) | 2.90 | 1,178 | 3,622 |

- **Finding the cross-check changes is 97% of the CPU's cost.** Without it,
  a move's row costs about 0.1 µs, and generating every legal move about as
  much again.
- **The finder costs about what a host leaf does** (2.7 against 2.9 µs a
  move). Both copy the board and apply the move with its full cross-check
  update. Today a greedy turn pays that for its 50 candidates; an
  action-value decision pays it for every legal move.
- **Racks with a blank** averaged 4,964 moves and 15.9 ms a decision on one
  thread (42 turns), against 521 moves and 1.4 ms without one (254 turns).
- **On 28 threads, the three stages run 3,350 decisions a second, 12.5
  times one thread's 268.** The efficiency cores and the all-core clock
  make 28 threads worth about 12 of one.

## The bus

Pinned host-to-device copies (`phase0_readings.py bus`) ran at **9 GB/s
alone and 6.4 GB/s while another stream computes**, from 384 KiB copies up.
An 8 KiB copy takes about 2.3 µs. Three runs alone gave 8.2 to 12.4 GB/s at
64 MiB: power management moves the link between PCIe generations.

What a decision of 524 moves (the median) sends:

| Layout | The position | The moves | A decision |
|---|---|---|---|
| A: encoded rows, FP32 | 75 KB (83 planes and 126 floats) | 580 B a move | about 380 KB: 60 µs at 6.4 GB/s |
| B: compact | about 2.1 KB (a `LeafState`, with its cross-check masks) | 16 B a move (`PackedMove`) | about 11 KB: about 4 µs |

At 6.4 GB/s, A's bus caps it at about 17,000 decisions a second, five times
the CPU's rate on 28 threads. Sending the planes as bytes and the move rows
in FP16 would halve it.

## What the readings say for phase 2

- **The CPU's cross-check finder holds layout A to about half of what
  self-play could gain.**
  - At 3,350 decisions a second on 28 threads, self-play's 24 decisions a
    game cost about 7 ms of the whole CPU, 97% of it finding cross-check
    changes. That caps self-play near 135 games a second, against today's
    55 and the 250 the value network's absence allows, before the CPU's
    other self-play work.
  - A search line would pay about 1.1 ms a ply at the median, against
    1.26 ms for today's whole line.
  - **Layouts B and C need the cross-check changes found on the device,**
    as PolicyBot's retired kernel did (commit 2a8bef5f). A CPU finder that
    computes only the changed squares, without the board's full cache
    update, is the other way.
- **Self-play's ceiling is about 250 games a second** (4.5 times today)
  until the other 4 ms move. The first of them to address is rack inference
  called one row at a time: it is the largest network cost left once the
  value network goes.
- **Head rows cost about 4 ms of GPU a game.** That is 0.10 to 0.15 µs a
  move with the cross-check input (phase 1's timing), at 1,250 moves a
  decision and 24 decisions a game: about as much as the 4 ms left over.
  Without the input, a head row costs 0.03 to 0.05 µs, about 1.5 ms a game.
  Phase 1's readings say whether the input buys enough ranking to pay for
  that.
- **The trunk's calls must batch across games.** A call costs 180 µs
  before its first row, so one trunk call a decision would cost about
  4.3 ms a game. Packed across self-play's 28 concurrent games, about
  28 positions a call, it costs about 0.4 ms a game.
- **The bus does not bind either layout.**

## Not yet measured

- **The CPU threads' time by stage** in self-play and the search: move
  generation, encoding, copies, waiting. It needs Nsight Systems' CPU
  sampling, which needs `kernel.perf_event_paranoid` at 2 or lower on the
  host. Today it is 4.
- **A factored head in the GPU move generator,** against the kernel as it
  is. It needs Nsight Compute, which needs the GPU's performance counters
  opened to the container: the host driver loaded with
  `NVreg_RestrictProfilingToAdminUsers=0`, or the container given
  `CAP_SYS_ADMIN`. It matters only if phase 1 finds the factored head ranks
  moves well enough, since layout C needs it.
