"""The deep_bot workload's trainer and measure sides (workloads/deep_bot.py),
and what its multi-model trainer shares with the known positions' tooling
(docs/plans/subtree_bot_generations.md): the models' kinds, their releases and
seeds, and the known positions."""

from scribblez.deep_bot.release import Layout

WORKLOAD = "deep_bot"
# The two models, by the names their files, record keys and params carry.
RACK = "rack"
VALUE = "value"
KINDS = (RACK, VALUE)
# A release holds the two exports and nothing else: the measure slots analyze
# the known positions, not the trainer.
LAYOUT = Layout(KINDS)
