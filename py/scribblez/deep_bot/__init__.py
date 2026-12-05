"""The deep_bot workload's trainer and measure sides (workloads/deep_bot.py),
and what its multi-model trainer shares with the known positions' tooling
(docs/plans/subtree_bot_generations.md): the models' kinds, their releases and
seeds, and the known positions."""

from scribblez.deep_bot.release import Layout

WORKLOAD = "deep_bot"
# The models, by the names their files, record keys and params carry: the rack
# inference model, the value network, and the draw network, which rates the
# refills' luck in self-play (docs/plans/deep_bot_luck_correction.md).
RACK = "rack"
VALUE = "value"
DRAW = "draw"
KINDS = (RACK, VALUE, DRAW)
# The models with a seed of their own. The draw network's is the value
# network's (units.py).
SEEDED = (RACK, VALUE)
# A release holds the exports and nothing else: the measure slots analyze
# the known positions, not the trainer.
LAYOUT = Layout(KINDS)
