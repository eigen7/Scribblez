"""The value head's losses (value_net/model.py's SoftWldHead), named here,
apart from the model, so the workload's params can check them in a worker
image without torch."""

CROSS_ENTROPY = "cross_entropy"
EXPECTED_SCORE_MSE = "expected_score_mse"
WLD_LOSSES = (CROSS_ENTROPY, EXPECTED_SCORE_MSE)
