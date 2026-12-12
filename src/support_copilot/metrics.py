from prometheus_client import Counter, Histogram

PREDICTIONS = Counter("predictions", "Number of predictions served")
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Time spent predicting, deciding, and recording the result",
)
INPUTS = Histogram(
    "prediction_input",
    "Number of words in the incoming support question",
    buckets=[3, 5, 7, 9, 11, 13, 15, 20, 30, 50],
)