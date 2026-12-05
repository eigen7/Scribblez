"""The value head's losses (value_net/model.py's SoftWldHead), named here,
apart from the model, so the workload's params can check them in a worker
image without torch."""

CROSS_ENTROPY = "cross_entropy"
EXPECTED_SCORE_MSE = "expected_score_mse"
WLD_LOSSES = (CROSS_ENTROPY, EXPECTED_SCORE_MSE)

# Whose luck the correction subtracts: the baseline rater's, or the draw
# network's where it rated the refill (engine data/luck_log.h), each a target.
LUCK_SOURCES = {"baseline": "luck", "network": "luck_network"}
